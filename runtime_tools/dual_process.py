"""Start and drain the two local product subprocesses.

The supervisor sends a random credential through private stdin pipes. EOF is
also the shutdown signal, so children stop if the supervisor disappears.
"""
from __future__ import annotations

from contextlib import contextmanager, suppress
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
from secrets import token_hex
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep

from app.product_ipc import ADDRESS, VERSION, ProductError, RuntimeClient, is_secret


class LifecycleError(RuntimeError):
    pass


def read_bootstrap(*, ui: bool = False) -> dict:
    """Read one small control frame without printing it."""
    try:
        raw = sys.stdin.buffer.readline(1025)
        if not raw.endswith(b"\n") or len(raw) > 1024:
            raise ValueError
        data = json.loads(raw)
        expected = {"v", "token", "ai_port"} if ui else {"v", "token"}
        if not isinstance(data, dict) or data.keys() != expected:
            raise ValueError
        if type(data["v"]) is not int or data["v"] != VERSION or not is_secret(data["token"]):
            raise ValueError
        if ui and (type(data["ai_port"]) is not int or not 0 < data["ai_port"] < 65536):
            raise ValueError
        return data
    except (OSError, ValueError, RecursionError):
        raise LifecycleError("Invalid private supervisor bootstrap") from None


def watch_supervisor(shutdown) -> None:
    def watch():
        try:
            sys.stdin.buffer.read(1)
        finally:
            shutdown()

    Thread(target=watch, name="dogbreedid-supervisor-pipe", daemon=True).start()


def write_endpoint(path: Path, port: int) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "v": VERSION, "pid": os.getpid(), "parent_pid": os.getppid(), "port": port,
    }), encoding="ascii")
    temporary.replace(path)


def _child(command, boot: dict) -> subprocess.Popen:
    process_group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {
        "start_new_session": True,
    }
    process = subprocess.Popen(command, stdin=subprocess.PIPE, **process_group)
    try:
        assert process.stdin is not None
        process.stdin.write(json.dumps({"v": VERSION, **boot}).encode("ascii") + b"\n")
        process.stdin.flush()
    except (OSError, KeyboardInterrupt):
        _stop(process, 2)
        raise
    return process


def _stop(process: subprocess.Popen | None, grace: float) -> None:
    if process is None:
        return
    if process.stdin is not None:
        try:
            process.stdin.close()
        except OSError:
            pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            # A Windows venv can launch a second Python PID. Terminate only
            # this owned process tree if the normal stdin drain timed out.
            system = Path(os.environ.get("SystemRoot", r"C:\Windows"))
            try:
                subprocess.run([str(system / "System32" / "taskkill.exe"), "/PID",
                                str(process.pid), "/T", "/F"], capture_output=True, timeout=10, check=False)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if process.poll() is None:
                process.kill()
            process.wait()
        else:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def _endpoint(process: subprocess.Popen, path: Path, deadline: float) -> tuple[int, int]:
    while monotonic() < deadline:
        if process.poll() is not None:
            raise LifecycleError(f"Child exited during startup (exit {process.returncode}).")
        try:
            with path.open(encoding="ascii") as stream:
                record = json.loads(stream.read(1024))
        except FileNotFoundError:
            sleep(0.05)
            continue
        except (OSError, ValueError):
            raise LifecycleError("Invalid child endpoint.") from None
        if (not isinstance(record, dict) or record.keys() != {"v", "pid", "parent_pid", "port"}
                or any(type(value) is not int for value in record.values()) or record["v"] != VERSION
                or not 0 < record["port"] < 65536 or record["pid"] <= 0):
            raise LifecycleError("Child endpoint or protocol mismatch.")
        owned = record["pid"] == process.pid or (os.name == "nt" and record["parent_pid"] == process.pid)
        if not owned:
            raise LifecycleError("Child endpoint or protocol mismatch.")
        return record["port"], record["pid"]
    raise LifecycleError("Child startup timed out.")


def _ui_ready(ui: subprocess.Popen, port: int, deadline: float) -> None:
    while monotonic() < deadline:
        if ui.poll() is not None:
            raise LifecycleError(f"UI exited during startup (exit {ui.returncode}).")
        connection = HTTPConnection(ADDRESS, port, timeout=2)
        try:
            connection.request("GET", "/config", headers={"Connection": "close"})
            response = connection.getresponse()
            if response.status == 200:
                config = json.loads(response.read(1024 * 1024))
                if isinstance(config, dict) and config.get("title") == "DogBreedID V2":
                    return
        except (OSError, HTTPException, ValueError):
            pass
        finally:
            connection.close()
        sleep(0.10)
    raise LifecycleError("Gradio UI did not become ready.")


@dataclass(frozen=True, slots=True)
class ProductProcesses:
    ai: subprocess.Popen
    ui: subprocess.Popen
    ui_port: int
    runtime: RuntimeClient
    ai_pid: int


@contextmanager
def launch_pair(ai_command, ui_command, *, startup_timeout: float = 180, shutdown_grace: float = 150):
    """Yield after authenticated AI readiness and a real Gradio readiness request."""
    ai = ui = None
    token = token_hex(32)
    with TemporaryDirectory(prefix="dogbreedid-v2-processes-") as directory:
        try:
            ai_record = Path(directory) / "ai.json"
            ai = _child([*ai_command, "--ready-file", str(ai_record)], {"token": token})
            ai_port, ai_pid = _endpoint(ai, ai_record, monotonic() + startup_timeout)
            runtime = RuntimeClient(ai_port, token)
            try:
                if runtime.health()["pid"] != ai_pid:
                    raise LifecycleError("Unexpected AI process at the loopback endpoint.")
            except ProductError as exc:
                raise LifecycleError(f"AI readiness failed ({exc.code}).") from None

            ui_record = Path(directory) / "ui.json"
            ui = _child([*ui_command, "--ready-file", str(ui_record)], {"token": token, "ai_port": ai_port})
            deadline = monotonic() + startup_timeout
            ui_port, _ = _endpoint(ui, ui_record, deadline)
            _ui_ready(ui, ui_port, deadline)
            yield ProductProcesses(ai, ui, ui_port, runtime, ai_pid)
        finally:
            try:
                _stop(ui, min(shutdown_grace, 20))
            finally:
                _stop(ai, shutdown_grace)

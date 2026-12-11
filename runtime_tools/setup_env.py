"""Prepare the pinned Colab candidate in its own Python 3.12 environment."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import unquote
from urllib.request import urlopen
import venv


ROOT = Path(__file__).resolve().parents[1]
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
PYPI = "https://pypi.org"
TORCH = {"torch": "2.9.1+cu128", "torchvision": "0.24.1+cu128"}
PIN_FILES = ("requirements-vlm-assistant.txt", "runtime_tools/requirements-colab.txt",
             "runtime_tools/constraints-torch.txt")
MARKER = ".dogbreedid-environment-sha256"
PROBE = """
import importlib.metadata as metadata
import json
import sys

names = json.loads(sys.argv[1])
versions = {dist.metadata["Name"].lower().replace("_", "-"): dist.version
            for dist in metadata.distributions() if dist.metadata["Name"]}
print(json.dumps({"prefix": sys.prefix, "base_prefix": sys.base_prefix,
                  "python": list(sys.version_info[:2]),
                  "versions": {name: versions.get(name.lower().replace("_", "-")) for name in names}}))
"""


class SetupError(RuntimeError):
    pass


def diagnostics(output: str) -> str:
    """Show actionable last lines without index URLs or credential-like strings."""
    output = re.sub(r"(?i)\b(?:https?|ftp)://[^\s'\"<>]+", "<url>", output)
    output = re.sub(r"(?i)\b(?:hf_|gh[pousr]_|github_pat_|pypi-|sk-)[a-z0-9_-]+", "<redacted>", output)
    output = re.sub(r"(?i)\b(Bearer\s+|(?:token|password|secret|api[_-]?key)\s*[:=]\s*)\S+",
                    r"\1<redacted>", output)
    return "\n".join(output.splitlines()[-12:])[-2500:]


def run_step(command: list[str], step: str) -> str:
    child_env = {key: value for key, value in os.environ.items()
                 if not key.upper().startswith(("PIP_", "UV_", "PYTHON"))}
    child_env["PIP_CONFIG_FILE"] = os.devnull
    try:
        result = subprocess.run(command, env=child_env, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", check=False)
    except OSError as exc:
        raise SetupError(f"{step}: {diagnostics(str(exc))}") from exc
    if result.returncode:
        message = diagnostics(result.stdout + "\n" + result.stderr)
        raise SetupError(f"{step}: exit {result.returncode}\n{message}".rstrip())
    return result.stdout


def read_pins(raw: bytes) -> dict[str, str]:
    return dict(line.strip().split("==", 1) for line in raw.decode("utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#"))


def registry_metadata(url: str, package: str) -> bytes:
    try:
        with urlopen(url, timeout=40) as response:
            return response.read()
    except HTTPError as exc:
        raise SetupError(f"{package}: registry HTTP {exc.code}") from exc
    except (OSError, ValueError) as exc:
        raise SetupError(f"{package}: registry metadata unavailable ({type(exc).__name__})") from exc


def confirm_wheels(requirements: dict[str, str]) -> None:
    from pip._vendor.packaging.tags import sys_tags
    from pip._vendor.packaging.utils import parse_wheel_filename

    supported = set(sys_tags())
    for name, version in TORCH.items():
        filename = f"{name}-{version}-cp312-cp312-manylinux_2_28_x86_64.whl"
        if not (parse_wheel_filename(filename)[3] & supported):
            raise SetupError(f"Unsupported wheel tag: {filename}")
        if filename not in unquote(registry_metadata(f"{TORCH_INDEX}/{name}/", name).decode()):
            raise SetupError(f"Official index is missing {filename}")
    for name, version in requirements.items():
        package = f"{name}=={version}"
        payload = json.loads(registry_metadata(f"{PYPI}/pypi/{name}/{version}/json", package))
        wheels = [item["filename"] for item in payload["urls"]
                  if item["filename"].endswith(".whl") and not item.get("yanked")]
        if not any(parse_wheel_filename(wheel)[3] & supported for wheel in wheels):
            raise SetupError(f"No compatible Linux wheel for {package}")


def target_python(target: Path) -> Path:
    config = target / "pyvenv.cfg"
    python = target / "bin/python"
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise SetupError(f"Choose a regular virtual environment directory: {target}")
    if target.is_dir() and any(target.iterdir()) and not config.is_file():
        raise SetupError(f"Choose an empty directory or an existing virtual environment: {target}")
    if not python.is_file():
        try:
            venv.EnvBuilder(with_pip=False).create(target)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SetupError(f"Virtual environment creation: {diagnostics(str(exc))}") from exc
    settings = dict(line.lower().split("=", 1) for line in config.read_text(encoding="utf-8").splitlines()
                    if "=" in line)
    if any(key.strip() == "include-system-site-packages" and value.strip() == "true"
           for key, value in settings.items()):
        raise SetupError("The selected venv must isolate system site packages")
    return python


def installed_versions(python: Path, target: Path, names: tuple[str, ...]) -> dict:
    raw = run_step([str(python), "-I", "-B", "-c", PROBE, json.dumps(names)], "Virtual environment interpreter")
    try:
        probe = json.loads(raw)
        isolated = (probe["python"] == [3, 12] and Path(probe["prefix"]).resolve() == target.resolve()
                    and Path(probe["base_prefix"]).resolve() != target.resolve())
        if not isolated:
            raise SetupError("Expected a Python 3.12 interpreter inside the selected virtual environment")
        return probe["versions"]
    except (KeyError, TypeError, ValueError) as exc:
        raise SetupError("Virtual environment interpreter emitted an invalid metadata report") from exc


def pip_command(python: Path) -> list[str]:
    pip = [str(python), "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    try:
        run_step([*pip, "--version"], "Virtual environment pip")
        return pip
    except SetupError as original:
        failures = [str(original)]
    uv = shutil.which("uv")
    attempts = []
    if uv:
        attempts.append(("Bootstrap pip with uv", [uv, "--no-config", "--no-cache", "pip", "install",
                                                   "--python", str(python), "--index-url", f"{PYPI}/simple", "pip"]))
    attempts.append(("Bootstrap pip with ensurepip", [str(python), "-I", "-B", "-m", "ensurepip", "--upgrade"]))
    for label, command in attempts:
        try:
            print(label, flush=True)
            run_step(command, label)
            run_step([*pip, "--version"], "Verify bootstrapped pip")
            return pip
        except SetupError as exc:
            failures.append(str(exc))
    raise SetupError("Could not bootstrap pip in the selected venv.\n" + "\n".join(failures))


def setup_environment(target: Path) -> None:
    native, extra, constraints = (ROOT / path for path in PIN_FILES)
    inputs = tuple(path.read_bytes() for path in (native, extra, constraints))
    required = read_pins(inputs[0]) | read_pins(inputs[1])
    if read_pins(inputs[2]) != TORCH:
        raise SetupError("PyTorch constraints differ from the pinned CUDA candidate")
    required.update(TORCH)
    names = tuple(required)
    fingerprint = sha256(b"\0".join(inputs)).hexdigest()
    python = target_python(target)
    marker = target / MARKER
    # Invalidate any stale success mark before operations that can fail.
    marker.unlink(missing_ok=True)
    current = installed_versions(python, target, names)
    pip = pip_command(python)
    print(f"Python venv: {python}", flush=True)
    if current != required:
        print("Checking pinned wheels in the venv", flush=True)
        run_step([str(python), "-I", "-B", str(Path(__file__).resolve()), "--check-wheels"], "Wheel compatibility")
        install = [*pip, "install", "--no-cache-dir", "--only-binary=:all:", "--index-url"]
        if any(current.get(name) != version for name, version in TORCH.items()):
            print("Installing pinned CUDA wheels", flush=True)
            run_step([*install, TORCH_INDEX, *(f"{name}=={version}" for name, version in TORCH.items())],
                     "PyTorch installation")
        print("Installing missing or mismatched Python dependencies", flush=True)
        run_step([*install, f"{PYPI}/simple", "-c", str(constraints), "-r", str(native), "-r", str(extra)],
                 "Dependency installation")
    else:
        print("Reusing the venv with matching packages", flush=True)
    run_step([*pip, "check"], "Dependency check")
    remaining = installed_versions(python, target, names)
    mismatch = [f"{name}: found {remaining.get(name)}, expected {version}"
                for name, version in required.items() if remaining.get(name) != version]
    if mismatch:
        raise SetupError("Installed version check:\n" + "\n".join(mismatch))
    with NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".environment-", dir=target, delete=False) as stream:
        stream.write(fingerprint + "\n")
    temporary = Path(stream.name)
    try:
        temporary.replace(marker)
    finally:
        temporary.unlink(missing_ok=True)
    print("Dependency pins and pip check passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--venv", type=Path)
    mode.add_argument("--check-wheels", action="store_true")
    args = parser.parse_args()
    try:
        if sys.version_info[:2] != (3, 12) or sys.platform != "linux" or platform.machine() != "x86_64":
            raise SetupError(f"Python 3.12 on Linux x86_64 required. Got Python {platform.python_version()} "
                             f"on {sys.platform}/{platform.machine()}")
        if args.check_wheels:
            if sys.prefix == sys.base_prefix:
                raise SetupError("Wheel compatibility must use the virtual environment interpreter")
            native, extra, _ = (ROOT / path for path in PIN_FILES)
            confirm_wheels(read_pins(native.read_bytes()) | read_pins(extra.read_bytes()))
        else:
            setup_environment(args.venv)
    except (SetupError, OSError, ImportError, ValueError) as exc:
        raise SystemExit("INCOMPATIBLE_ENVIRONMENT: " + diagnostics(str(exc))) from None


if __name__ == "__main__":
    main()

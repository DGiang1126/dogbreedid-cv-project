"""AI-side product projection and authenticated loopback HTTP server."""
from __future__ import annotations

from dataclasses import dataclass, field
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import os
from threading import Lock
from uuid import uuid4

from app.cnn_output import DemoError, format_prediction
from app.product_ipc import (
    ADDRESS, MAX_REQUEST, MAX_RESPONSE, RPC_PATH, VERSION,
    ProductError, is_id, is_secret, json_bytes, request_parts,
)
from app.v2_presentation import branch_panel, image_data
from app.vlm_integration import CNNInput, SessionHandle
from app.vlm_runtime import NativeRuntime
from src.vlm import contracts as c


_LOG = logging.getLogger(__name__)
_SESSION_LIMIT = 128


@dataclass(slots=True)
class _Lease:
    handle: SessionHandle
    ticket: tuple[str, CNNInput] | None = None
    lock: Lock = field(default_factory=Lock)
    closed: bool = False


class ProductWorker:
    """Route opaque handles to the one NativeRuntime. UI state never enters here."""

    def __init__(self, runtime: NativeRuntime) -> None:
        self._runtime = runtime
        self._sessions: dict[str, _Lease] = {}
        self._lock = Lock()
        self._closed = False

    def start(self) -> None:
        self._runtime.start()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._sessions.clear()
        self._runtime.shutdown()

    def create_session(self) -> str:
        with self._lock:
            if self._closed or len(self._sessions) >= _SESSION_LIMIT:
                raise ProductError("unavailable")
            token = uuid4().hex
            self._sessions[token] = _Lease(self._runtime.create_session())
            return token

    def _lease(self, session: str) -> _Lease:
        with self._lock:
            lease = self._sessions.get(session)
        if lease is None or lease.closed:
            raise ProductError("session_gone")
        return lease

    def close_session(self, session: str) -> None:
        with self._lock:
            lease = self._sessions.pop(session, None)
        if lease is not None:
            with lease.lock:
                lease.closed = True
                lease.ticket = None
                self._runtime.close_session(lease.handle)

    def set_image(self, session: str, raw: bytes) -> bool:
        lease = self._lease(session)
        with lease.lock:
            lease.ticket = None
            return self._runtime.set_image(lease.handle, raw)

    def set_mode(self, session: str, mode: c.CNNMode) -> None:
        lease = self._lease(session)
        with lease.lock:
            lease.ticket = None
            self._runtime.set_mode(lease.handle, mode)

    def clear(self, session: str) -> None:
        lease = self._lease(session)
        with lease.lock:
            lease.ticket = None
            self._runtime.clear(lease.handle)

    def view(self, session: str) -> dict:
        view = self._runtime.view(self._lease(session).handle)
        status = view.session.cnn_decision.status
        return {
            "revision": view.session.revision, "selected": view.session.image_digest is not None,
            "cnn_status": status.value if status is not None else None,
            "branches": {branch.value: branch_panel(self._runtime, view, branch) for branch in c.Branch},
        }

    def is_current(self, session: str, revision: int) -> bool:
        return self._runtime.is_current(self._lease(session).handle, revision)

    def preview(self, session: str, revision: int) -> dict | None:
        preview = self._runtime.preview(self._lease(session).handle, revision)
        if preview is None:
            return None
        return {"original": image_data(preview.original, original=True),
                "preprocessed": image_data(preview.preprocessed)}

    def begin_prediction(self, session: str) -> str:
        lease = self._lease(session)
        with lease.lock:
            ticket = self._runtime.begin_prediction(lease.handle)
            token = uuid4().hex
            lease.ticket = token, ticket
            return token

    def predict(self, session: str, *, ticket: str | None = None) -> dict | None:
        lease = self._lease(session)
        bound = None
        if ticket is not None:
            with lease.lock:
                if lease.ticket is None or lease.ticket[0] != ticket:
                    return None
                _, bound = lease.ticket
                lease.ticket = None
        # Long calls never hold a lease lock. Core owns stale-result protection.
        result = self._runtime.predict(lease.handle, ticket=bound)
        if result is None:
            return None
        status, breed, confidence, latency, top5, _, _ = format_prediction(result.prediction)
        return {"revision": result.revision, "status": status, "breed": breed, "confidence": confidence,
                "latency": latency, "top5": list(top5.items())}

    def explain(self, session: str, *, expected_revision: int) -> str | None:
        result = self._runtime.explain(self._lease(session).handle, expected_revision=expected_revision)
        return image_data(result.image) if result is not None else None

    def request_comparison(self, session: str) -> None:
        self._runtime.request_comparison(self._lease(session).handle)

    def ask_assistant(self, session: str, question: str | None = None) -> None:
        self._runtime.ask_assistant(self._lease(session).handle, question)


class ProductServer(ThreadingHTTPServer):
    """Serve only RPC on loopback. Each connection can run independently."""

    daemon_threads = False
    request_queue_size = 32

    def __init__(self, worker: ProductWorker, token: str, *, port: int = 0) -> None:
        if not is_secret(token):
            raise ValueError("invalid internal credential")
        self.worker = worker
        self.authorization = f"Bearer {token}"
        super().__init__((ADDRESS, port), _Handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(12)
        return connection, address


class _Handler(BaseHTTPRequestHandler):
    server: ProductServer

    def log_message(self, format, *args) -> None:
        # Never log uploads, raw questions, credentials or request payloads.
        return

    def _reply(self, code: int, data: dict) -> None:
        raw = json_bytes(data)
        if len(raw) > MAX_RESPONSE:
            raw = json_bytes({"v": VERSION, "id": data["id"], "error": "inference_error"})
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            # A disconnected client cannot cancel native work.
            return

    def do_POST(self) -> None:
        if self.path != RPC_PATH:
            self._reply(404, {})
            return
        auth = self.headers.get_all("Authorization", [])
        if len(auth) != 1 or not compare_digest(auth[0].encode("latin1"), self.server.authorization.encode("ascii")):
            self._reply(401, {})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()
                or len(lengths[0]) > 9 or self.headers.get("Transfer-Encoding") is not None
                or self.headers.get_content_type() != "application/json"):
            self._reply(400, {})
            return
        size = int(lengths[0])
        if not 0 < size <= MAX_REQUEST:
            self._reply(413, {})
            return
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError
            data = c.decode_json(raw)
            identifier = data.get("id") if isinstance(data, dict) else None
            if not is_id(identifier):
                raise ValueError
        except (ValueError, OSError, RecursionError):
            self._reply(400, {})
            return
        envelope = {"v": VERSION, "id": identifier}
        try:
            op, args = request_parts(data)
            envelope["result"] = {"pid": os.getpid()} if op == "health" else getattr(self.server.worker, op)(**args)
        except ProductError as exc:
            envelope["error"] = exc.code
        except KeyError:
            envelope["error"] = "session_gone"
        except c.ContractError:
            envelope["error"] = "invalid_input"
        except DemoError:
            envelope["error"] = "inference_error"
        except Exception as exc:
            _LOG.error("AI request failed (%s)", type(exc).__name__)
            envelope["error"] = "inference_error"
        self._reply(200, envelope)

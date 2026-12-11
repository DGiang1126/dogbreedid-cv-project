"""Versioned loopback RPC for the presentation-facing NativeRuntime operations.

Every call has its own HTTP connection. JSON carries validated presentation
data and bounded base64 images. Runtime handles and CNN tickets stay in AI.
"""
from __future__ import annotations

from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from http.client import HTTPConnection, HTTPException
import json
import math
import re
from typing import Protocol
from uuid import uuid4

from app.cnn_output import MAX_FILE_BYTES
from src.vlm import contracts as c


VERSION = 1
ADDRESS = "127.0.0.1"
RPC_PATH = "/rpc"
MAX_QUESTION = 1000
MAX_BASE64 = ((MAX_FILE_BYTES + 2) // 3) * 4
MAX_REQUEST = MAX_BASE64 + 4096
MAX_RESPONSE = 4 * 1024 * 1024
ERRORS = frozenset({
    "invalid_input", "inference_error", "session_gone", "protocol_mismatch", "unavailable", "timeout",
})
_COMMANDS = {
    "health": (), "create_session": (),
    "close_session": ("session",), "clear": ("session",), "view": ("session",),
    "set_mode": ("session", "mode"), "set_image": ("session", "image"),
    "preview": ("session", "revision"), "is_current": ("session", "revision"),
    "begin_prediction": ("session",), "predict": ("session", "ticket"),
    "explain": ("session", "revision"), "request_comparison": ("session",),
    "ask_assistant": ("session", "question"),
}
_ID = re.compile(r"[a-f0-9]{32}")
_SECRET = re.compile(r"[a-f0-9]{64}")
_DATA = re.compile(r"data:image/(?:jpeg|png);base64,[A-Za-z0-9+/]+={0,2}")


class ProductError(Exception):
    """A stable error code without native exception text or caller data."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class ProductRuntime(Protocol):
    def start(self) -> None: ...
    def shutdown(self) -> None: ...
    def create_session(self) -> str: ...
    def close_session(self, session: str) -> None: ...
    def set_image(self, session: str, raw: bytes) -> bool: ...
    def set_mode(self, session: str, mode: c.CNNMode) -> None: ...
    def clear(self, session: str) -> None: ...
    def view(self, session: str) -> dict: ...
    def is_current(self, session: str, revision: int) -> bool: ...
    def preview(self, session: str, revision: int) -> dict | None: ...
    def begin_prediction(self, session: str) -> str: ...
    def predict(self, session: str, *, ticket: str | None = None) -> dict | None: ...
    def explain(self, session: str, *, expected_revision: int) -> str | None: ...
    def request_comparison(self, session: str) -> None: ...
    def ask_assistant(self, session: str, question: str | None = None) -> None: ...


def json_bytes(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode("ascii")


def is_id(value: object) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def is_secret(value: object) -> bool:
    return isinstance(value, str) and _SECRET.fullmatch(value) is not None


def _revision(value: object) -> bool:
    return type(value) is int and 0 <= value <= (2**53 - 1)


def request_parts(data: object) -> tuple[str, dict]:
    if not isinstance(data, dict) or set(data) != {"v", "id", "op", "args"} or not is_id(data["id"]):
        raise ProductError("invalid_input")
    if type(data["v"]) is not int or data["v"] != VERSION:
        raise ProductError("protocol_mismatch")
    op, args = data["op"], data["args"]
    if not isinstance(op, str) or op not in _COMMANDS or not isinstance(args, dict) or set(args) != set(_COMMANDS[op]):
        raise ProductError("invalid_input")
    if "session" in args and not is_id(args["session"]):
        raise ProductError("invalid_input")
    if "ticket" in args and args["ticket"] is not None and not is_id(args["ticket"]):
        raise ProductError("invalid_input")
    if "revision" in args and not _revision(args["revision"]):
        raise ProductError("invalid_input")
    if "question" in args and args["question"] is not None:
        question = args["question"]
        if not isinstance(question, str) or len(question) > MAX_QUESTION:
            raise ProductError("invalid_input")
    if op == "set_mode":
        try:
            args["mode"] = c.CNNMode(args["mode"])
        except (ValueError, TypeError):
            raise ProductError("invalid_input") from None
    if op == "set_image":
        image = args["image"]
        if not isinstance(image, str) or len(image) > MAX_BASE64:
            raise ProductError("invalid_input")
        try:
            raw = b64decode(image, validate=True)
        except (ValueError, Base64Error):
            raise ProductError("invalid_input") from None
        if len(raw) > MAX_FILE_BYTES:
            raise ProductError("invalid_input")
        args = {"session": args["session"], "raw": raw}
    if op == "explain":
        args["expected_revision"] = args.pop("revision")
    return op, args


def _image(value: object) -> bool:
    return (isinstance(value, str) and len(value) < MAX_RESPONSE and _DATA.fullmatch(value) is not None
            and len(value.split(",", 1)[1]) % 4 == 0)


def _number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _text(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 6000


def _optional_text(value: object) -> bool:
    return value is None or _text(value)


def _pairs(data: object, value_check) -> bool:
    return isinstance(data, list) and len(data) <= 30 and all(
        isinstance(pair, list) and len(pair) == 2 and _text(pair[0]) and value_check(pair[1]) for pair in data
    )


def _panel(data: object, *, assistant: bool) -> bool:
    common = {"status", "label", "notice", "profile"}
    extra = ({"retrieval", "latency_ms", "attributes", "uncertainty", "answer", "abstention", "sources"}
             if assistant else {"latency_ms", "top5", "assessment"})
    if not isinstance(data, dict) or not common <= data.keys() <= common | extra:
        return False
    if not isinstance(data["status"], str) or data["status"] not in _STATUSES or not _text(data["label"]):
        return False
    for field in data.keys() - {"status", "label"}:
        value = data[field]
        if field == "latency_ms":
            valid = value is None or (_number(value) and value >= 0)
        elif field == "top5":
            valid = _pairs(value, _number) and len(value) == 5
        elif field == "attributes":
            valid = _pairs(value, _text)
        elif field == "sources":
            valid = isinstance(value, list) and len(value) <= 100 and all(
                isinstance(item, dict) and item.keys() == {"title", "url"} and _text(item["title"])
                and _text(item["url"]) and item["url"].startswith(("https://", "http://")) for item in value
            )
        else:
            valid = _optional_text(value)
        if not valid:
            return False
    result_keys = {"top5", "attributes", "answer", "abstention", "sources", "assessment", "latency_ms", "uncertainty"}
    return data["status"] == c.RuntimeStatus.OK.value or not result_keys.intersection(data)


_STATUSES = frozenset(item.value for item in c.RuntimeStatus)
_CNN_STATUSES = frozenset(item.value for item in c.CNNStatus)


def _view(value: object) -> bool:
    if not isinstance(value, dict) or value.keys() != {"revision", "selected", "cnn_status", "branches"}:
        return False
    branches = value["branches"]
    status = value["cnn_status"]
    return (
        _revision(value["revision"]) and type(value["selected"]) is bool
        and (status is None or isinstance(status, str) and status in _CNN_STATUSES)
        and isinstance(branches, dict) and branches.keys() == {"comparison", "assistant"}
        and _panel(branches["comparison"], assistant=False) and _panel(branches["assistant"], assistant=True)
    )


def _prediction(value: object) -> bool:
    return (
        isinstance(value, dict) and value.keys() == {"revision", "status", "breed", "confidence", "latency", "top5"}
        and _revision(value["revision"]) and all(_text(value[key]) for key in ("status", "breed", "confidence", "latency"))
        and _pairs(value["top5"], _number) and len(value["top5"]) <= 5
        and all(0 <= pair[1] <= 1 for pair in value["top5"])
    )


_RESULT = {
    "health": lambda v: isinstance(v, dict) and v.keys() == {"pid"} and type(v["pid"]) is int and v["pid"] > 0,
    "create_session": is_id, "begin_prediction": is_id,
    "set_image": lambda v: type(v) is bool, "is_current": lambda v: type(v) is bool,
    "view": _view,
    "predict": lambda v: v is None or _prediction(v),
    "explain": lambda v: v is None or _image(v),
    "preview": lambda v: v is None or (
        isinstance(v, dict) and v.keys() == {"original", "preprocessed"} and all(map(_image, v.values()))
    ),
}


def _result(op: str, value: object):
    validator = _RESULT.get(op)
    if not (validator(value) if validator is not None else value is None):
        raise ProductError("protocol_mismatch")
    return value


class RuntimeClient:
    """Presentation facade for UI processes. No model modules are imported."""

    def __init__(self, port: int, token: str, *, timeout: float = 10, inference_timeout: float = 90) -> None:
        if type(port) is not int or not 0 < port < 65536 or not is_secret(token):
            raise ValueError("invalid loopback configuration")
        self._port = port
        self._token = token
        self._timeout = timeout
        self._inference_timeout = inference_timeout

    def _call(self, op: str, **args):
        identifier = uuid4().hex
        body = json_bytes({"v": VERSION, "id": identifier, "op": op, "args": args})
        if len(body) > MAX_REQUEST:
            raise ProductError("invalid_input")
        timeout = self._inference_timeout if op in ("predict", "explain") else self._timeout
        connection = HTTPConnection(ADDRESS, self._port, timeout=timeout)
        try:
            connection.request("POST", RPC_PATH, body=body, headers={
                "Authorization": f"Bearer {self._token}", "Content-Type": "application/json",
                "Connection": "close",
            })
            response = connection.getresponse()
            if response.status != 200:
                raise ProductError("unavailable" if response.status in (401, 503) else "protocol_mismatch")
            length = response.length
            if length is None or not 0 < length <= MAX_RESPONSE:
                raise ProductError("protocol_mismatch")
            raw = response.read(length)
            if len(raw) != length:
                raise ProductError("protocol_mismatch")
        except TimeoutError:
            raise ProductError("timeout") from None
        except (OSError, HTTPException):
            raise ProductError("unavailable") from None
        finally:
            connection.close()
        try:
            data = c.decode_json(raw)
        except (c.ContractError, RecursionError):
            raise ProductError("protocol_mismatch") from None
        if (
            not isinstance(data, dict) or data.get("id") != identifier
            or type(data.get("v")) is not int or data["v"] != VERSION
        ):
            raise ProductError("protocol_mismatch")
        if data.keys() == {"v", "id", "error"} and isinstance(data["error"], str) and data["error"] in ERRORS:
            raise ProductError(data["error"])
        if data.keys() != {"v", "id", "result"}:
            raise ProductError("protocol_mismatch")
        return _result(op, data["result"])

    def health(self) -> dict:
        return self._call("health")

    def start(self) -> None:
        self.health()

    def shutdown(self) -> None:
        """The supervisor drains the AI process after UI shutdown."""

    def create_session(self) -> str:
        return self._call("create_session")

    def close_session(self, session: str) -> None:
        self._call("close_session", session=session)

    def set_image(self, session: str, raw: bytes) -> bool:
        if type(raw) is not bytes or len(raw) > MAX_FILE_BYTES:
            raise ProductError("invalid_input")
        return self._call("set_image", session=session, image=b64encode(raw).decode("ascii"))

    def set_mode(self, session: str, mode: c.CNNMode) -> None:
        self._call("set_mode", session=session, mode=mode.value)

    def clear(self, session: str) -> None:
        self._call("clear", session=session)

    def view(self, session: str) -> dict:
        return self._call("view", session=session)

    def is_current(self, session: str, revision: int) -> bool:
        return self._call("is_current", session=session, revision=revision)

    def preview(self, session: str, revision: int) -> dict | None:
        return self._call("preview", session=session, revision=revision)

    def begin_prediction(self, session: str) -> str:
        return self._call("begin_prediction", session=session)

    def predict(self, session: str, *, ticket: str | None = None) -> dict | None:
        return self._call("predict", session=session, ticket=ticket)

    def explain(self, session: str, *, expected_revision: int) -> str | None:
        return self._call("explain", session=session, revision=expected_revision)

    def request_comparison(self, session: str) -> None:
        self._call("request_comparison", session=session)

    def ask_assistant(self, session: str, question: str | None = None) -> None:
        self._call("ask_assistant", session=session, question=question)

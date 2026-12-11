"""Gradio V2 page, typed UI event endpoints, and the V1-compatible predict API."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from typing import Literal

import gradio as gr
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app.cnn_output import DemoError, FIT_MODE, MAX_FILE_BYTES, STANDARD_MODE
from app.product_ipc import MAX_QUESTION, ProductError, ProductRuntime
from src.vlm import contracts as c


_ASSETS = Path(__file__).with_name("v2_ui")
_IDLE_SECONDS = 30 * 60
_SESSION_LIMIT = 64
_MAX_EPOCH = 2**31 - 1
_NO_CACHE = {"Cache-Control": "no-store"}
_BAD_IMAGE = "Không đọc được ảnh. Vui lòng chọn ảnh JPG, PNG hoặc WebP hợp lệ."
_IMAGE_TOO_LARGE = "Ảnh vượt giới hạn 10 MB. Vui lòng chọn ảnh nhỏ hơn."
_STALE = "Thao tác đã được thay thế."


def _response(data: dict, *, code: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=code, headers=_NO_CACHE)


@dataclass(slots=True)
class _Page:
    handle: str
    touched: float
    epoch: int = 0
    lanes: dict[str, int] = field(default_factory=dict)
    closed: bool = False
    lock: Lock = field(default_factory=Lock)

    def advance(self, epoch: int) -> None:
        if self.closed or epoch <= self.epoch:
            raise HTTPException(409, _STALE)
        self.epoch = epoch
        self.lanes.clear()

    def accept_lane(self, name: str, epoch: int, sequence: int) -> None:
        if self.closed or epoch != self.epoch or sequence <= self.lanes.get(name, 0):
            raise HTTPException(409, _STALE)
        self.lanes[name] = sequence


class _Pages:
    """One server-owned runtime handle per Gradio tab. Tokens stay in the page closure."""

    def __init__(self, runtime: ProductRuntime, clock: Callable[[], float]) -> None:
        self.runtime = runtime
        self.clock = clock
        self._lock = Lock()
        self._pages: dict[str, _Page] = {}

    def create(self) -> str:
        self.reap()
        with self._lock:
            if len(self._pages) >= _SESSION_LIMIT:
                raise HTTPException(503, "Đã đạt giới hạn phiên đang mở.")
            token = token_urlsafe(32)
            self._pages[token] = _Page(self.runtime.create_session(), self.clock())
            return token

    def get(self, token: str | None) -> _Page:
        expired = None
        with self._lock:
            page = self._pages.get(token)
            if page is not None and self.clock() - page.touched >= _IDLE_SECONDS:
                expired = self._pages.pop(token)
                page = None
            if page is not None:
                page.touched = self.clock()
        if expired is not None:
            self._close(expired)
        if page is None:
            raise HTTPException(404, "Phiên đã kết thúc.")
        return page

    def discard(self, token: str | None) -> None:
        with self._lock:
            page = self._pages.pop(token, None)
        if page is not None:
            self._close(page)

    def _close(self, page: _Page) -> None:
        with page.lock:
            page.closed = True
            with suppress(ProductError):
                self.runtime.close_session(page.handle)

    def reap(self) -> None:
        with self._lock:
            now = self.clock()
            expired = [self._pages.pop(key) for key, page in list(self._pages.items())
                       if now - page.touched >= _IDLE_SECONDS]
        for page in expired:
            self._close(page)

    def close(self) -> None:
        with self._lock:
            pages = list(self._pages.values())
            self._pages.clear()
        for page in pages:
            self._close(page)


class _Action(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    name: Literal["mode", "predict", "explain", "comparison", "assistant", "observe"]
    epoch: int = Field(ge=1, le=_MAX_EPOCH, strict=True)
    sequence: int = Field(default=1, ge=1, le=_MAX_EPOCH, strict=True)
    mode: c.CNNMode | None = None
    question: str | None = Field(default=None, max_length=MAX_QUESTION)


def _check_origin(request: Request) -> None:
    # This API is addressed by the mounted Gradio page. Never allow another
    # origin to create a browser session or make credentialed operations.
    if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        raise HTTPException(403, "Yêu cầu khác nguồn bị chặn.")


def _ensure_current(page: _Page, epoch: int, *, lane: str | None = None, sequence: int = 0) -> None:
    if page.closed or page.epoch != epoch or (lane is not None and page.lanes.get(lane) != sequence):
        raise HTTPException(409, _STALE)


def _preview(runtime: ProductRuntime, page: _Page, epoch: int, revision: int, notice: str | None) -> dict:
    try:
        images = runtime.preview(page.handle, revision) or {}
    except (DemoError, OSError, ValueError, ProductError) as exc:
        if isinstance(exc, ProductError) and exc.code not in ("invalid_input", "inference_error"):
            raise
        images = {}
        notice = "Không tạo được bản xem trước ảnh."
    with page.lock:
        _ensure_current(page, epoch)
        if not runtime.is_current(page.handle, revision):
            raise HTTPException(409, _STALE)
        selected = runtime.view(page.handle)["selected"]
    return {"epoch": epoch, "selected": selected, "notice": notice, **images}


def _set_photo(runtime: ProductRuntime, page: _Page, epoch: int, mode: c.CNNMode, raw: bytes | None,
               notice: str | None) -> dict:
    with page.lock:
        page.advance(epoch)
        runtime.set_mode(page.handle, mode)
        if raw is None:
            runtime.clear(page.handle)
        elif not runtime.set_image(page.handle, raw):
            notice = _BAD_IMAGE
        revision = runtime.view(page.handle)["revision"]
    return _preview(runtime, page, epoch, revision, notice)


def _set_mode(runtime: ProductRuntime, page: _Page, body: _Action) -> dict:
    if body.mode is None:
        raise HTTPException(422, "Thiếu chế độ xử lý ảnh.")
    with page.lock:
        page.advance(body.epoch)
        runtime.set_mode(page.handle, body.mode)
        revision = runtime.view(page.handle)["revision"]
    return _preview(runtime, page, body.epoch, revision, None)


def _predict(runtime: ProductRuntime, page: _Page, epoch: int) -> dict:
    with page.lock:
        page.advance(epoch)
        try:
            ticket = runtime.begin_prediction(page.handle)
        except (c.ContractError, ProductError) as exc:
            if isinstance(exc, ProductError) and exc.code != "invalid_input":
                raise
            return {"epoch": epoch, "notice": "Vui lòng tải ảnh hợp lệ trước."}
    try:
        result = runtime.predict(page.handle, ticket=ticket)
        panel = dict(result, status=result["status"].replace("**", "")) if result is not None else None
        notice = None
    except (DemoError, c.ContractError, ProductError) as exc:
        if isinstance(exc, ProductError) and exc.code not in ("invalid_input", "inference_error"):
            raise
        result, panel, notice = None, None, "Không thể dự đoán ảnh này. Vui lòng thử lại."
    with page.lock:
        _ensure_current(page, epoch)
        if notice is None and (result is None or not runtime.is_current(page.handle, result["revision"])):
            raise HTTPException(409, _STALE)
    return {"epoch": epoch, "cnn": panel, "notice": notice}


def _explain(runtime: ProductRuntime, page: _Page, body: _Action) -> dict:
    with page.lock:
        page.accept_lane("explain", body.epoch, body.sequence)
        view = runtime.view(page.handle)
        if view["cnn_status"] == c.CNNStatus.OOD_REJECT.value:
            return {"epoch": body.epoch, "notice": "Ảnh ngoài phạm vi CNN. Grad-CAM không khả dụng."}
        revision = view["revision"]
    try:
        overlay = runtime.explain(page.handle, expected_revision=revision)
        notice = None
    except (DemoError, c.ContractError, ProductError) as exc:
        if isinstance(exc, ProductError) and exc.code not in ("invalid_input", "inference_error"):
            raise
        overlay = None
        notice = "Grad-CAM cần kết quả CNN hiện hành và ảnh hợp lệ."
    with page.lock:
        _ensure_current(page, body.epoch, lane="explain", sequence=body.sequence)
        if not runtime.is_current(page.handle, revision):
            raise HTTPException(409, _STALE)
    return {"epoch": body.epoch, "overlay": overlay, "notice": notice}


def _admit(runtime: ProductRuntime, page: _Page, body: _Action) -> dict:
    lane = "comparison" if body.name == "comparison" else "assistant"
    if body.name == "assistant" and (body.question is None or not body.question.strip()):
        raise HTTPException(422, "Nhập câu hỏi trước khi gửi.")
    with page.lock:
        page.accept_lane(lane, body.epoch, body.sequence)
        if lane == "comparison":
            runtime.request_comparison(page.handle)
        else:
            runtime.ask_assistant(page.handle, body.question if body.name == "assistant" else None)
    return {"epoch": body.epoch, "sequence": body.sequence}


def _bind_ui_routes(app: FastAPI, runtime: ProductRuntime, pages: _Pages) -> None:
    @app.post("/v2/ui/session")
    def open_session(request: Request):
        _check_origin(request)
        return _response({"token": pages.create()}, code=201)

    @app.delete("/v2/ui/session")
    def close_session(request: Request, x_dogbreed_session: str | None = Header(default=None)):
        _check_origin(request)
        pages.discard(x_dogbreed_session)
        return Response(status_code=204, headers=_NO_CACHE)

    @app.put("/v2/ui/photo")
    async def photo(request: Request, mode: c.CNNMode, epoch: int = Query(ge=1, le=_MAX_EPOCH),
                    x_dogbreed_session: str | None = Header(default=None)):
        _check_origin(request)
        page = await run_in_threadpool(pages.get, x_dogbreed_session)
        # A hosted upload becomes an owned buffer. No path or URL is accepted here.
        buffer = bytearray()
        async for chunk in request.stream():
            if len(buffer) + len(chunk) > MAX_FILE_BYTES:
                data = await run_in_threadpool(_set_photo, runtime, page, epoch, mode, None, _IMAGE_TOO_LARGE)
                return _response(data)
            buffer.extend(chunk)
        return _response(await run_in_threadpool(_set_photo, runtime, page, epoch, mode, bytes(buffer) or None, None))

    @app.post("/v2/ui/action")
    def action(request: Request, body: _Action, x_dogbreed_session: str | None = Header(default=None)):
        _check_origin(request)
        page = pages.get(x_dogbreed_session)
        if body.name == "mode":
            data = _set_mode(runtime, page, body)
        elif body.name == "predict":
            data = _predict(runtime, page, body.epoch)
        elif body.name == "explain":
            data = _explain(runtime, page, body)
        else:
            data = _admit(runtime, page, body)
        return _response(data)

    @app.get("/v2/ui/status")
    def status(request: Request, epoch: int = Query(ge=0, le=_MAX_EPOCH),
               x_dogbreed_session: str | None = Header(default=None)):
        _check_origin(request)
        page = pages.get(x_dogbreed_session)
        with page.lock:
            _ensure_current(page, epoch)
            view = runtime.view(page.handle)
            result = {branch.value: {
                "sequence": page.lanes.get(branch.value, 0),
                **view["branches"][branch.value],
            } for branch in c.Branch}
        return _response({"epoch": epoch, **result})


def _registered_upload(demo: gr.Blocks, root: Path, value: object) -> Path:
    # Require membership before doing any filesystem work on a caller value.
    if not isinstance(value, str) or value not in demo.upload_file_set:
        raise gr.Error("Chỉ nhận tệp đã tải lên ứng dụng.", print_exception=False)
    path = Path(value)
    try:
        resolved = path.resolve(strict=True)
        if path != resolved or not resolved.is_relative_to(root) or not resolved.is_file():
            raise OSError
    except OSError:
        raise gr.Error("Không tìm thấy tệp đã tải lên.", print_exception=False) from None
    return resolved


def _bind_predict(demo: gr.Blocks, runtime: ProductRuntime) -> None:
    # Use baseline component types for Gradio client serialization. These
    # outputs are API transport only. The page never writes them to its panels.
    anchor = gr.Button(visible=False)
    picture = gr.File(label="Chọn ảnh JPG, PNG hoặc WebP", file_types=[".jpg", ".jpeg", ".png", ".webp"],
                      visible=False)
    mode = gr.Radio(
        [("Chuẩn E4 — CenterCrop", STANDARD_MODE), ("Giữ trọn ảnh — Padding", FIT_MODE)],
        label="Chế độ xử lý ảnh", value=STANDARD_MODE, visible=False,
    )
    root = Path(picture.GRADIO_CACHE).resolve()

    async def local_upload_only(value):
        # Gradio 6.28 calls the move hook before invoking an endpoint even
        # when component preprocessing is false. Never delegate URL fetching.
        return str(_registered_upload(demo, root, value))

    picture.async_move_resource_to_block_cache = local_upload_only
    outputs = [
        gr.Markdown(visible=False),
        gr.Textbox(label="Giống dự đoán", visible=False),
        gr.Textbox(label="Độ tin cậy đã hiệu chỉnh", visible=False),
        gr.Textbox(label="Thời gian chạy mô hình", visible=False),
        gr.Label(label="5 giống có khả năng cao nhất", num_top_classes=5, visible=False),
        gr.Image(label="Grad-CAM trên vùng ảnh mô hình quan sát", type="pil", visible=False),
        gr.Markdown(visible=False),
        gr.State(),
    ]

    def empty(message):
        return (f"⚠️ {message}", "", "", "", {}, None, "", None)

    def predict(path, mode=STANDARD_MODE):
        if path is None:
            return empty("Vui lòng tải ảnh JPG, PNG hoặc WebP trước.")
        try:
            selected_mode = c.CNNMode(mode)
        except ValueError:
            return empty("Chế độ xử lý ảnh không hợp lệ. Hãy chọn standard hoặc fit.")
        try:
            file = _registered_upload(demo, root, path.get("path") if isinstance(path, dict) else None)
            with file.open("rb") as stream:
                raw = stream.read(MAX_FILE_BYTES + 1)
        except OSError:
            return empty(_BAD_IMAGE)
        if len(raw) > MAX_FILE_BYTES:
            return empty(_IMAGE_TOO_LARGE)
        handle = None
        try:
            handle = runtime.create_session()
            runtime.set_mode(handle, selected_mode)
            if not runtime.set_image(handle, raw):
                return empty(_BAD_IMAGE)
            result = runtime.predict(handle)
            if result is not None:
                status, breed, confidence, latency = (result[key] for key in ("status", "breed", "confidence", "latency"))
                return (status, breed, confidence, latency, dict(result["top5"]), None, "",
                        {"revision": result["revision"]})
            return empty("Không thể dự đoán ảnh này. Vui lòng thử lại.")
        except ProductError as exc:
            return empty(_service_error(exc.code)[1])
        except (DemoError, c.ContractError):
            return empty("Không thể dự đoán ảnh này. Vui lòng thử lại.")
        finally:
            if handle is not None:
                with suppress(ProductError):
                    runtime.close_session(handle)

    anchor.click(predict, inputs=[picture, mode], outputs=outputs, api_name="predict", preprocess=False)


def _service_error(code: str) -> tuple[int, str]:
    return {
        "unavailable": (503, "Dịch vụ AI chưa khả dụng."),
        "protocol_mismatch": (503, "Giao thức nội bộ của dịch vụ AI không tương thích."),
        "timeout": (504, "Hết thời gian chờ dịch vụ AI."),
        "session_gone": (404, "Phiên AI đã kết thúc. Vui lòng tải lại trang."),
        "invalid_input": (422, "Dữ liệu gửi tới dịch vụ AI không hợp lệ."),
    }.get(code, (502, "Dịch vụ AI không xử lý được yêu cầu."))


def build_app(runtime: ProductRuntime, *, clock: Callable[[], float] = monotonic) -> FastAPI:
    pages = _Pages(runtime, clock)

    async def prune_sessions():
        while True:
            await asyncio.sleep(60)
            await run_in_threadpool(pages.reap)

    @asynccontextmanager
    async def lifespan(_app):
        runtime.start()
        reaper = asyncio.create_task(prune_sessions())
        try:
            yield
        finally:
            reaper.cancel()
            with suppress(asyncio.CancelledError):
                await reaper
            await run_in_threadpool(pages.close)
            await run_in_threadpool(runtime.shutdown)

    app = FastAPI(title="DogBreedID V2", lifespan=lifespan, docs_url=None, redoc_url=None)
    @app.exception_handler(ProductError)
    async def product_error(_request: Request, error: ProductError):
        status, message = _service_error(error.code)
        return _response({"detail": message, "error": error.code}, code=status)

    _bind_ui_routes(app, runtime, pages)
    with gr.Blocks(title="DogBreedID V2", analytics_enabled=False, delete_cache=(300, 900)) as demo:
        gr.HTML(html_template=(_ASSETS / "panels.html").read_text(encoding="utf-8"),
                js_on_load=(_ASSETS / "events.js").read_text(encoding="utf-8"), apply_default_css=False)
        _bind_predict(demo, runtime)
    app.state.demo = demo
    return gr.mount_gradio_app(
        app, demo.queue(default_concurrency_limit=1), path="/", ssr_mode=False,
        css=(_ASSETS / "product.css").read_text(encoding="utf-8"), max_file_size=MAX_FILE_BYTES,
        show_error=False, enable_monitoring=False, footer_links=["api"], mcp_server=False,
        theme=gr.themes.Base(font=["system-ui", "sans-serif"], font_mono=["monospace"]),
    )

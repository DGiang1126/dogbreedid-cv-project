"""Development-only contract, race and data boundary tests for the V2 page."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import os
from pathlib import Path
import socket
import subprocess
from threading import Event, Thread
from time import monotonic
from unittest.mock import Mock

from fastapi.testclient import TestClient
from gradio_client import Client, handle_file
import httpx
from PIL import Image, ImageDraw, ImageOps
import pytest
import uvicorn

from app.gradio_v2 import build_app as build_product_app
from app.product_worker import ProductWorker
from app.vlm_runtime import create_native_runtime
from src.vlm import contracts as c
from src.vlm.assistant import BackendFailure
from test_gradio_app import service as cnn_service  # Synthetic CPU CNN with the real inference service
from vlm_foundation.test_vlm_runtime import FixtureCNN, drivers, png


def build_app(runtime, **kwargs):
    return build_product_app(ProductWorker(runtime), **kwargs)


def sample_png(tmp_path):
    path = tmp_path / "demo-fixture.png"
    image = Image.new("RGB", (640, 420), "#e0e9da")
    draw = ImageDraw.Draw(image)
    draw.ellipse((95, 335, 542, 393), fill="#c2d3b9")
    draw.ellipse((216, 233, 423, 387), fill="#ba7845")
    draw.polygon([(232, 173), (212, 57), (312, 129)], fill="#513623")
    draw.polygon([(326, 124), (429, 56), (412, 190)], fill="#513623")
    draw.ellipse((219, 112, 423, 302), fill="#c99460")
    draw.ellipse((273, 210, 370, 279), fill="#ead3af")
    for x in (274, 356):
        draw.ellipse((x, 182, x + 15, 197), fill="#21251e")
    draw.ellipse((310, 220, 333, 239), fill="#332e24")
    image.save(path)
    return path


@pytest.fixture
def ui_runtime(tmp_path, drivers):
    cnn = FixtureCNN()
    cnn.preview = Mock(side_effect=lambda image, mode: (
        ImageOps.pad(image, (224, 224)) if mode == "fit" else ImageOps.fit(image, (224, 224))
    ))
    return create_native_runtime(cnn, qwen_model_dir=tmp_path / "mock-snapshot"), cnn


class Tab:
    def __init__(self, connection):
        self.client = connection
        response = connection.post("/v2/ui/session")
        assert response.status_code == 201
        assert response.headers["cache-control"] == "no-store"
        self.headers = {"X-DogBreed-Session": response.json()["token"]}

    def photo(self, data=None, *, epoch=1, mode="standard"):
        return self.client.put("/v2/ui/photo", params={"epoch": epoch, "mode": mode},
                               content=data, headers=self.headers)

    def action(self, name, epoch, **params):
        return self.client.post("/v2/ui/action", headers=self.headers, json={"name": name, "epoch": epoch, **params})

    def status(self, epoch):
        return self.client.get("/v2/ui/status", params={"epoch": epoch}, headers=self.headers)

    def close(self):
        return self.client.delete("/v2/ui/session", headers=self.headers)


def await_branch(tab, epoch, branch):
    stop = monotonic() + 5
    while monotonic() < stop:
        response = tab.status(epoch)
        assert response.status_code == 200
        state = response.json()[branch]
        if state["status"] not in ("pending", "running"):
            return state
        Event().wait(0.01)
    pytest.fail(f"timed out waiting for {branch}")


def test_v2_boot_and_api_shapes(ui_runtime):
    runtime, _ = ui_runtime
    app = build_app(runtime)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        config = client.get("/config").json()
        assert config["title"] == "DogBreedID V2"
        assert not config["analytics_enabled"]
        blocks = {component["id"]: component for component in config["components"]}
        events = [event for event in config["dependencies"] if event["api_visibility"] == "public"]
        assert len(events) == 1 and events[0]["api_name"] == "predict"
        signature = [blocks[i]["type"] for i in events[0]["outputs"]]
        assert signature == ["markdown", "textbox", "textbox", "textbox", "label", "image", "markdown", "state"]
        mode = blocks[events[0]["inputs"][1]]
        assert mode["props"]["value"] == "standard"
        assert all(not blocks[i]["props"].get("visible") for i in events[0]["outputs"])
        tab = Tab(client)
        assert tab.status(0).json()["comparison"]["status"] == "disabled"
        assert tab.close().status_code == 204
        assert tab.status(0).status_code == 404
    assert runtime._worker is not None and not runtime._worker.is_alive() and not runtime._sessions


@pytest.mark.parametrize("outcome", tuple(c.CNNStatus))
def test_one_image_drives_cnn_and_vlm_with_correct_policy(ui_runtime, drivers, outcome):
    runtime, cnn = ui_runtime
    cnn.status = outcome
    with TestClient(build_app(runtime)) as client:
        tab = Tab(client)
        photo = tab.photo(png(), mode="fit").json()
        assert photo["selected"] and photo["original"].startswith("data:image/jpeg;base64,")
        assert photo["preprocessed"].startswith("data:image/png;base64,")
        assert cnn.preview.call_args.args[1] == "fit"
        cnn_response = tab.action("predict", epoch=2).json()["cnn"]
        assert cnn.predict_image.call_args.args[2] == "fit"
        assert bool(cnn_response["top5"]) == (outcome is not c.CNNStatus.OOD_REJECT)
        assert bool(cnn_response["confidence"]) == (outcome is not c.CNNStatus.OOD_REJECT)
        assert "ms" in cnn_response["latency"]
        explanation = tab.action("explain", 2).json()
        assert bool(explanation.get("overlay")) == (outcome is not c.CNNStatus.OOD_REJECT)
        assert tab.action("comparison", 2).status_code == 200
        comparison = await_branch(tab, 2, "comparison")
        if outcome is c.CNNStatus.OOD_REJECT:
            assert comparison["status"] == "disabled" and "top5" not in comparison
            assert not drivers.events
        else:
            assert comparison["status"] == "ok" and len(comparison["top5"]) == 5
            assert comparison["top5"][0] == ["Malamute", 10]
            if outcome is c.CNNStatus.E7_REJECT:
                assert "tham khảo" in comparison["notice"]
            else:
                assert comparison["assessment"] == "Bất đồng Top-1 với CNN"
        assert tab.action("observe", 2, sequence=1).status_code == 200
        observed = await_branch(tab, 2, "assistant")
        assert observed["status"] == "ok" and "attributes" in observed
        assert "answer" not in observed and "sources" not in observed
        if outcome is not c.CNNStatus.ACCEPT:
            assert tab.action("assistant", 2, sequence=2, question="Chó trong ảnh thuộc giống gì?").status_code == 200
            assert await_branch(tab, 2, "assistant")["status"] == "disabled"


def test_sources_are_from_the_validated_result_and_only_for_accepted_cnn(ui_runtime, drivers, monkeypatch):
    runtime, _ = ui_runtime
    real_generate = runtime._adapters.generate
    invalid = [False]

    def generate(*args, **kwargs):
        reply = real_generate(*args, **kwargs)
        if not invalid[0]:
            return reply
        import json
        from dataclasses import replace
        raw = json.loads(reply.raw_output)
        raw["source_ids"] = ["outside-source"]
        return replace(reply, raw_output=json.dumps(raw))

    monkeypatch.setattr(runtime._adapters, "generate", generate)
    with TestClient(build_app(runtime)) as client:
        tab = Tab(client)
        assert tab.photo(png()).status_code == 200 and tab.action("predict", 2).status_code == 200
        assert tab.action("assistant", 2, sequence=1, question="Siberian Husky có đặc điểm gì?").status_code == 200
        hit = await_branch(tab, 2, "assistant")
        assert hit["retrieval"] == "Đã tìm thấy trong KB" and hit["sources"]
        request = next(event[2] for event in drivers.events if event[0] == "qwen-prepare")
        approved = runtime.citation_sources[request.allowed_source_ids[0]]
        assert hit["sources"] == [{"title": approved.title, "url": approved.url}]
        invalid[0] = True
        assert tab.action("assistant", 2, sequence=2, question="Chó trong ảnh thuộc giống gì?").status_code == 200
        rejected = await_branch(tab, 2, "assistant")
        assert rejected["status"] == "invalid_output" and "sources" not in rejected and "answer" not in rejected
        assert tab.action("assistant", 2, sequence=3, question="Tra cứu giống Poodle").status_code == 200
        assert await_branch(tab, 2, "assistant")["retrieval"] == "Tên giống chưa rõ"


def test_two_tabs_keep_independent_selection_mode_and_lane_orders(ui_runtime):
    runtime, cnn = ui_runtime
    with TestClient(build_app(runtime)) as client:
        one, two = Tab(client), Tab(client)
        assert one.headers != two.headers
        photo1 = one.photo(png("red")).json()
        photo2 = two.photo(png("blue"), mode="fit").json()
        assert photo1["original"] != photo2["original"]
        assert one.action("predict", 2).status_code == two.action("predict", 2).status_code == 200
        assert [call.args[2] for call in cnn.predict_image.call_args_list] == ["standard", "fit"]
        one.action("comparison", 2, sequence=9)
        assert await_branch(one, 2, "comparison")["status"] == "ok"
        assert one.action("assistant", 2, sequence=5, question="Mô tả ảnh").status_code == 200
        assert one.action("assistant", 2, sequence=4, question="Đây là giống chó gì?").status_code == 409
        assert await_branch(one, 2, "assistant")["sequence"] == 5
        assert one.status(2).json()["comparison"]["sequence"] == 9
        assert two.status(2).json()["assistant"]["status"] == "disabled"
        assert one.close().status_code == 204
        assert two.action("explain", 2).json()["overlay"].startswith("data:image/")


@pytest.mark.parametrize("change", ["clear", "mode", "image"])
def test_late_cnn_is_discarded_before_api_can_publish(ui_runtime, monkeypatch, change):
    runtime, cnn = ui_runtime
    entered, release = Event(), Event()
    original = cnn.predict_image.side_effect
    def slow(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(cnn.predict_image, "side_effect", slow)

    with TestClient(build_app(runtime)) as client:
        tab = Tab(client)
        tab.photo(png())
        with ThreadPoolExecutor() as pool:
            old = pool.submit(tab.action, "predict", 2)
            try:
                assert entered.wait(5)
                if change == "mode":
                    accepted = tab.action("mode", 3, mode="fit")
                else:
                    accepted = tab.photo(None if change == "clear" else png("blue"), epoch=3)
                assert accepted.status_code == 200
            finally:
                release.set()
            assert old.result(5).status_code == 409
        assert tab.status(2).status_code == 409
        assert tab.status(3).json()["comparison"]["status"] == "disabled"
        assert tab.photo(png("green"), epoch=1).status_code == 409


def test_background_worker_timeout_busy_and_oom_do_not_block_cnn(ui_runtime, drivers, monkeypatch):
    runtime, _ = ui_runtime
    now = [0.0]
    monkeypatch.setattr(runtime._controller, "_clock", lambda: now[0])
    monkeypatch.setattr(runtime._controller, "_queue_limit", 1)
    entered, release = Event(), Event()
    original = runtime._adapters.classify
    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    monkeypatch.setattr(runtime._adapters, "classify", slow)
    drivers.qwen_failure = BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=True)
    with TestClient(build_app(runtime)) as client:
        one, two = Tab(client), Tab(client)
        for tab in (one, two):
            tab.photo(png())
            tab.action("predict", 2)
        try:
            assert one.action("comparison", 2).status_code == 200 and entered.wait(5)
            assert one.status(2).json()["comparison"]["status"] == "running"
            now[0] = 30
            assert one.status(2).json()["comparison"]["status"] == "timeout"
            assert one.action("observe", 2).status_code == 200
            assert one.status(2).json()["assistant"]["status"] == "pending"
            assert two.action("observe", 2).status_code == 200
            assert two.status(2).json()["assistant"]["status"] == "busy"
            assert two.action("explain", 2).json()["overlay"]
            assert not drivers.events
        finally:
            release.set()
        assert await_branch(one, 2, "assistant")["status"] == "resource_exhausted"
        assert one.status(2).json()["comparison"]["status"] == "timeout"
        assert two.action("predict", 3).json()["cnn"]["breed"] == "Golden Retriever"


def test_expiry_and_path_tripwires_avoid_read_or_dispatch(ui_runtime, monkeypatch, tmp_path):
    runtime, cnn = ui_runtime
    now = [0.0]
    original = Image.open
    def tripwire(src, *args, **kwargs):
        assert not isinstance(src, (str, Path)), "upload decoder attempted to open a path"
        return original(src, *args, **kwargs)
    monkeypatch.setattr(Image, "open", tripwire)
    with TestClient(build_app(runtime, clock=lambda: now[0])) as client:
        tab = Tab(client)
        synthetic = tmp_path / "protected-artifact" / "test.png"
        for value in (str(synthetic).encode(), b"not a file"):
            epoch = 1 if value != b"not a file" else 2
            response = tab.photo(value, epoch=epoch)
            assert response.status_code == 200 and not response.json()["selected"]
        assert tab.action("predict", 3).json()["notice"]
        cnn.predict_image.assert_not_called()
        assert tab.action("assistant", 3, question="Ảnh có gì?", profile="forged").status_code == 422
        assert client.post("/v2/ui/session", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert client.get("/v2/ui/status", params={"epoch": 3}, headers={"X-DogBreed-Session": "forged"}).status_code == 404
        now[0] = 1800
        assert tab.status(3).status_code == 404
        assert not runtime._sessions


@contextmanager
def running(app):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, timeout_graceful_shutdown=3))
    thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        for _ in range(300):
            if server.started:
                break
            if not thread.is_alive():
                pytest.fail("server exited during startup")
            Event().wait(0.01)
        assert server.started
        yield f"http://127.0.0.1:{sock.getsockname()[1]}/"
    finally:
        server.should_exit = True
        thread.join(8)
        sock.close()
        assert not thread.is_alive()


def test_public_predict_with_real_gradio_client_and_cpu_fixture(cnn_service, tmp_path, monkeypatch):
    runtime = create_native_runtime(cnn_service, enable_comparison=False)
    image = sample_png(tmp_path)
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    native = cnn_service.predict_image
    modes = []
    def record(image, digest, mode):
        modes.append(mode)
        return native(image, digest, mode)
    monkeypatch.setattr(cnn_service, "predict_image", record)
    with running(build_app(runtime)) as url:
        with closing(Client(url, verbose=False)) as client, httpx.Client(base_url=url, trust_env=False) as http:
            for kwargs in ({}, {"mode": "fit"}):
                result = client.predict(handle_file(str(image)), api_name="/predict", **kwargs)
                assert len(result) == 7 and result[1] == "Miniature Poodle"
                assert tuple(type(value) for value in result) == (str, str, str, str, dict, type(None), str)
                assert result[2].endswith("%") and result[3].endswith(" ms")
            assert modes == ["standard", "fit"]
            assert "Không đọc được ảnh" in client.predict(handle_file(str(broken)), api_name="/predict")[0]
            tab = Tab(http)
            assert tab.photo(image.read_bytes()).json()["selected"]
            assert tab.action("predict", 2).json()["cnn"]["breed"] == "Miniature Poodle"
            assert tab.action("comparison", 2).status_code == 200
            assert await_branch(tab, 2, "comparison")["status"] == "unavailable"
            assert tab.action("explain", 2).json()["overlay"]
            tab.close()


def test_gradio_remote_and_unregistered_uploads_never_reach_cnn(ui_runtime, tmp_path, monkeypatch):
    from gradio import processing_utils
    runtime, cnn = ui_runtime
    download = Mock(side_effect=AssertionError("network fetch forbidden"))
    monkeypatch.setattr(processing_utils, "async_ssrf_protected_download", download)
    unregistered = tmp_path / "scorer-only" / "fake.png"
    unregistered.parent.mkdir()
    unregistered.write_bytes(png())
    with running(build_app(runtime)) as url:
        with httpx.Client(base_url=url, trust_env=False) as client:
            for path in ("https://external.invalid/fake.png", str(unregistered)):
                response = client.post("/gradio_api/run/predict", json={
                    "data": [{"path": path, "meta": {"_type": "gradio.FileData"}}, "standard"],
                })
                assert response.status_code >= 400
        assert not download.called and not cnn.predict_image.called


@pytest.mark.skipif(not os.getenv("DOGBREED_PLAYWRIGHT_MODULE"), reason="browser runner is optional")
def test_browser_blocks_late_cnn_and_timer_after_clear_and_can_capture(ui_runtime, tmp_path):
    runtime, _ = ui_runtime
    image = sample_png(tmp_path)
    with running(build_app(runtime)) as url:
        subprocess.run(
            ["node", str(Path(__file__).with_name("gradio_v2_browser.cjs")), url, str(image)],
            check=True, timeout=75, env=os.environ.copy(),
        )

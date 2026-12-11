"""Actual HTTP IPC between an AI fixture subprocess and the product UI subprocess."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from time import monotonic
from uuid import uuid4

from gradio_client import Client, handle_file
import httpx
import pytest

from app.product_ipc import ADDRESS, MAX_REQUEST, RPC_PATH, VERSION, ProductError, RuntimeClient, json_bytes
from runtime_tools.dual_process import launch_pair
from src.vlm import contracts as c
from test_gradio_v2 import Tab, await_branch, sample_png
from vlm_foundation.test_vlm_runtime import png


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def processes(tmp_path):
    native_python = os.environ.get("DOGBREED_TEST_AI_PYTHON", sys.executable)
    ui_python = os.environ.get("DOGBREED_TEST_UI_PYTHON", sys.executable)
    ai = [native_python, "-B", str(ROOT / "tests/ipc_ai_fixture.py"), "--controls", str(tmp_path)]
    ui = [ui_python, "-B", str(ROOT / "scripts/run_ui_v2.py"), "--port", "0"]
    with launch_pair(ai, ui, startup_timeout=45, shutdown_grace=8) as pair:
        yield pair
    assert pair.ai.poll() is not None and pair.ui.poll() is not None


def _url(pair):
    return f"http://{ADDRESS}:{pair.ui_port}/"


def _wire(client, body, *, token=None, length=None):
    conn = HTTPConnection(ADDRESS, client._port, timeout=3)
    try:
        conn.request("POST", RPC_PATH, body=body, headers={
            "Authorization": "Bearer " + (token or client._token),
            "Content-Type": "application/json",
            "Content-Length": str(len(body) if length is None else length),
        })
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def _message(op, args=None, *, version=VERSION):
    return {"v": version, "id": uuid4().hex, "op": op, "args": args or {}}


def test_authenticated_readiness_message_bounds_and_paths(processes, tmp_path):
    client = processes.runtime
    assert client.health()["pid"] == processes.ai_pid
    ready = _message("health")
    assert _wire(client, json_bytes(ready)) == (200, {
        "v": VERSION, "id": ready["id"], "result": {"pid": processes.ai_pid},
    })
    assert _wire(client, json_bytes(ready), token="0" * 64)[0] == 401
    mismatch = _message("health", version=VERSION + 1)
    assert _wire(client, json_bytes(mismatch)) == (200, {
        "v": VERSION, "id": mismatch["id"], "error": "protocol_mismatch",
    })
    assert _wire(client, b'{"v":1,"v":2}')[0] == 400
    assert _wire(client, b"", length=MAX_REQUEST + 1)[0] == 413
    protected = tmp_path / "synthetic-protected" / "scorer.png"
    protected.parent.mkdir()
    protected.write_bytes(png())
    session = client.create_session()
    fake = _message("set_image", {"session": session, "path": str(protected)})
    assert _wire(client, json_bytes(fake))[1]["error"] == "invalid_input"
    invalid = _message("set_image", {"session": session, "image": "not-base64!"})
    assert _wire(client, json_bytes(invalid))[1]["error"] == "invalid_input"
    too_long = _message("ask_assistant", {"session": session, "question": "x" * 1001})
    assert _wire(client, json_bytes(too_long))[1]["error"] == "invalid_input"
    unknown = _message("view", {"session": "a" * 32})
    assert _wire(client, json_bytes(unknown))[1]["error"] == "session_gone"
    assert not (tmp_path / "forbidden-read").exists()
    assert client.view(session)["selected"] is False
    client.close_session(session)


def test_ui_round_trip_predict_preview_gradcam_and_vlm(processes, tmp_path):
    url = _url(processes)
    sample = sample_png(tmp_path)
    with closing(Client(url, verbose=False)) as pub, httpx.Client(base_url=url, trust_env=False) as http:
        standard = pub.predict(handle_file(str(sample)), api_name="/predict")
        fit = pub.predict(handle_file(str(sample)), mode="fit", api_name="/predict")
        for output in (standard, fit):
            assert len(output) == 7
            assert output[1:4] == ("Golden Retriever", "55.00%", "1.5 ms")
            assert isinstance(output[4], dict) and output[5:] == (None, "")
        one, two = Tab(http), Tab(http)
        a, b = one.photo(png("red")).json(), two.photo(png("blue"), mode="fit").json()
        assert a["original"] != b["original"]
        assert b["preprocessed"].startswith("data:image/png;base64,")
        assert one.action("predict", 2).json()["cnn"]["breed"] == "Golden Retriever"
        assert one.action("explain", 2).json()["overlay"].startswith("data:image/png;base64,")
        assert one.action("comparison", 2).status_code == 200
        state = await_branch(one, 2, "comparison")
        assert state["status"] == "ok" and state["top5"][0] == ["Malamute", 10]
        assert one.action("assistant", 2, question="Siberian Husky có đặc điểm gì?").status_code == 200
        state = await_branch(one, 2, "assistant")
        assert state["status"] == "ok" and state["answer"] and state["sources"]
        assert two.status(1).json()["assistant"]["status"] == "disabled"
        assert one.close().status_code == 204 and two.status(1).status_code == 200


def _until_present(path):
    deadline = monotonic() + 6
    while not path.exists() and monotonic() < deadline:
        Event().wait(0.01)
    assert path.exists()


def test_timeout_and_late_cnn_do_not_block_clear_change_or_poll(processes, tmp_path):
    client = processes.runtime
    fast = RuntimeClient(client._port, client._token, inference_timeout=0.2)
    session = client.create_session()
    assert client.set_image(session, png())
    ticket = client.begin_prediction(session)
    pause = tmp_path / "hold-cnn"
    entered = tmp_path / "cnn-entered"
    pause.touch()
    try:
        with pytest.raises(ProductError, match="timeout"):
            fast.predict(session, ticket=ticket)
        _until_present(entered)
        assert client.view(session)["cnn_status"] is None
        client.clear(session)
        assert client.set_image(session, png("blue"))
        newer = client.begin_prediction(session)
        assert client.predict(session, ticket=ticket) is None
    finally:
        pause.unlink(missing_ok=True)
    assert client.predict(session, ticket=newer)["breed"] == "Golden Retriever"
    client.close_session(session)

    entered.unlink()
    pause.touch()
    with httpx.Client(base_url=_url(processes), trust_env=False) as http:
        tab = Tab(http)
        tab.photo(png("green"))
        with ThreadPoolExecutor() as pool:
            old = pool.submit(tab.action, "predict", 2)
            try:
                _until_present(entered)
                assert tab.status(2).status_code == 200
                assert tab.photo(None, epoch=3).status_code == 200
                assert tab.photo(png(), epoch=4, mode="fit").json()["selected"]
            finally:
                pause.unlink(missing_ok=True)
            assert old.result(timeout=5).status_code == 409
        assert tab.status(2).status_code == 409
        assert tab.status(4).json()["comparison"]["status"] == "disabled"

        hold_vlm = tmp_path / "hold-vlm"
        hold_vlm.touch()
        try:
            assert tab.action("predict", 5).status_code == 200
            assert tab.action("comparison", 5).status_code == 200
            _until_present(tmp_path / "vlm-entered")
            assert tab.status(5).json()["comparison"]["status"] == "running"
            assert tab.photo(None, epoch=6).status_code == 200
            assert tab.photo(png("blue"), epoch=7).status_code == 200
            assert tab.action("observe", 7).status_code == 200
            # Clear revokes publication, but the old physical job still owns the slot.
            assert tab.status(7).json()["assistant"]["status"] == "pending"
        finally:
            hold_vlm.unlink(missing_ok=True)
        assert await_branch(tab, 7, "assistant")["status"] == "ok"
        assert tab.status(7).json()["comparison"]["status"] == "disabled"


def test_ui_reports_unavailable_when_ai_exits(processes):
    with httpx.Client(base_url=_url(processes), trust_env=False) as http:
        tab = Tab(http)
        assert tab.photo(png()).json()["selected"]
        # Trigger the same graceful stop as supervisor EOF, keeping the UI alive.
        processes.ai.stdin.close()
        assert processes.ai.wait(timeout=8) == 0
        response = tab.status(1)
        assert response.status_code == 503 and response.json()["error"] == "unavailable"
        assert http.get("/config").status_code == 200
        with pytest.raises(ProductError, match="unavailable"):
            processes.runtime.health()


@pytest.mark.skipif(not os.getenv("DOGBREED_PLAYWRIGHT_MODULE"), reason="browser runner is optional")
def test_real_dual_process_browser_guards(processes, tmp_path):
    sample = sample_png(tmp_path)
    env = os.environ.copy()
    env.pop("DOGBREED_UI_SCREENSHOT", None)
    subprocess.run(
        ["node", str(ROOT / "tests/gradio_v2_browser.cjs"), _url(processes), str(sample)],
        check=True, timeout=75, env=env,
    )

"""Native runtime composition tests with synthetic uploads and mocked model I/O."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib import metadata
from io import BytesIO
from pathlib import Path
import socket
import subprocess
import sys
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, call

from PIL import Image, PngImagePlugin
import pytest

from app import vlm_runtime as runtime
from src.vlm import contracts as c, qwen_backend
from src.vlm.assistant import BackendFailure, GenerationReply, InputEvidence, PreparedCall
from src.vlm.zero_shot import BackendScoreOutput, Siglip2Backend

from . import fixtures as f


ROOT = Path(__file__).resolve().parents[2]
COMPARISON, ASSISTANT = c.Branch
S = c.RuntimeStatus


def png(color="red", *, metadata=None):
    stream = BytesIO()
    info = PngImagePlugin.PngInfo()
    if metadata is not None:
        info.add_text("expected_answer", metadata)
    Image.new("RGB", (5, 4), color).save(stream, "PNG", pnginfo=info)
    return stream.getvalue()


class FixtureCNN:
    root = ROOT
    names = f.CANONICAL_NAMES
    device = "cuda:0"
    status = c.CNNStatus.ACCEPT

    def __init__(self):
        self.predict_image = Mock(side_effect=self.predict)
        self.explain_image = Mock(side_effect=self.explain)

    def predict(self, image, digest, mode):
        result = {
            "status": self.status.value, "image_digest": digest, "mode": mode, "latency_ms": 1.5,
            "accepted": self.status is c.CNNStatus.ACCEPT, "ood": {"is_ood": self.status is c.CNNStatus.OOD_REJECT},
        }
        if self.status is not c.CNNStatus.OOD_REJECT:
            result.update(class_id=24, name=self.names[24], confidence=0.55, top5={self.names[24]: 0.55})
        return result

    def explain(self, image, digest, prediction, mode):
        assert prediction["image_digest"] == digest and prediction["mode"] == mode
        if prediction["status"] == c.CNNStatus.OOD_REJECT.value:
            raise ValueError("OOD denied by CNN service")
        assert prediction["class_id"] == 24
        return image.copy()


@pytest.fixture
def drivers(monkeypatch):
    return mock_drivers(monkeypatch)


def mock_drivers(monkeypatch):
    resources = Mock()
    state = SimpleNamespace(events=[], resource=resources, encoder_failure=None, qwen_failure=None)
    monkeypatch.setattr(runtime, "_check_gpu", resources)

    class Encoder:
        def __init__(self, **options):
            state.events.append(("siglip-new", options))

        def score_image(self, image, prompts, *, profile, **pins):
            state.events.append(("siglip-score", profile, image, prompts, pins))
            if state.encoder_failure is not None:
                raise state.encoder_failure
            return BackendScoreOutput(f.TIED_SCORES, c.ScoreType.LOGIT)

    class Qwen:
        def __init__(self, path, *, trusted_profile):
            self.profile = trusted_profile
            state.events.append(("qwen-new", self, path))

        def close(self):
            state.events.append(("qwen-close", self))

        def count_context_tokens(self, context):
            return len(context.split())

        def prepare(self, request, prompt, *, profile, limits):
            state.events.append(("qwen-prepare", self, request))
            return PreparedCall(request, InputEvidence(1000, self.count_context_tokens(request.kb_context), "a" * 64))

        def generate(self, prepared, *, profile, limits):
            state.events.append(("qwen-generate", self, prepared.payload))
            if state.qwen_failure is not None:
                raise state.qwen_failure
            query = prepared.payload
            observe = query.operation is c.Operation.ATTRIBUTES
            raw = f.json_bytes({
                "attributes": [], "answer_vi": None if observe else "Câu trả lời fixture.",
                "disposition": "not_applicable" if observe else "answered", "uncertainty": "low",
                "abstention_reason": None, "source_ids": list(query.allowed_source_ids[:1]),
            }).decode()
            return GenerationReply(raw, 1, 20)

    monkeypatch.setattr(runtime, "Siglip2Backend", Encoder)
    monkeypatch.setattr(runtime, "QwenLocalBackend", Qwen)
    return state


@pytest.fixture
def product(tmp_path, drivers):
    cnn = FixtureCNN()
    service = runtime.create_native_runtime(cnn, qwen_model_dir=tmp_path / "configured-qwen")
    yield service, cnn
    assert service.shutdown(timeout=5)


def select(service, image=None):
    handle = service.create_session()
    assert service.set_image(handle, png() if image is None else image)
    return handle


def await_state(service, handle, branch):
    limit = monotonic() + 5
    waiting = Event()
    while monotonic() < limit:
        view = service.view(handle)
        state = view.session.branch_states[branch]
        if state.status not in (S.PENDING, S.RUNNING):
            return state
        waiting.wait(0.005)
    pytest.fail(f"{branch.value} did not complete")


@pytest.mark.parametrize("mode", tuple(c.CNNMode))
@pytest.mark.parametrize("status", tuple(c.CNNStatus))
def test_cnn_interface_tickets_and_gradcam_use_the_selected_buffer(product, mode, status):
    service, cnn = product
    cnn.status = status
    raw = png()
    handle = select(service, raw)
    service.set_mode(handle, mode)
    predicted = service.predict(handle)
    image, digest, received_mode = cnn.predict_image.call_args.args
    assert image.tobytes() == bytes((255, 0, 0)) * 20
    assert digest == sha256(raw).hexdigest() and received_mode == mode.value
    assert predicted.prediction == cnn.predict(image, digest, mode.value)
    view = service.view(handle).session
    assert predicted.revision == view.revision
    assert view.cnn_decision.status is status
    assert view.cnn_decision.class_id == (None if status is c.CNNStatus.OOD_REJECT else 24)
    if status is c.CNNStatus.OOD_REJECT:
        with pytest.raises(ValueError, match="OOD denied"):
            service.explain(handle)
    else:
        result = service.explain(handle)
        assert result.revision == predicted.revision and result.image.tobytes() == image.tobytes()
    service.clear(handle)
    assert not service.is_current(handle, predicted.revision)
    with pytest.raises(c.ContractError, match="current CNN decision"):
        service.explain(handle)


@pytest.mark.parametrize("change", [
    {"image_digest": "a" * 64}, {"mode": "fit"}, {"class_id": 25}, {"class_id": True},
    {"accepted": False}, {"ood": {"is_ood": True}},
])
def test_incompatible_cnn_result_is_held_as_error(product, change):
    service, cnn = product
    handle = select(service)
    cnn.predict_image.side_effect = lambda *args: dict(cnn.predict(*args), **change)
    with pytest.raises(c.ContractError):
        service.predict(handle)
    assert service.view(handle).session.cnn_decision.state is c.CNNState.ERROR
    assert service.request_comparison(handle).status is S.DISABLED


@pytest.mark.parametrize("operation", ["predict", "explain"])
def test_stale_cnn_and_gradcam_callbacks_are_discarded(product, operation):
    service, cnn = product
    handle = select(service)
    entered, release = Event(), Event()
    if operation == "explain":
        assert service.predict(handle) is not None
    adapter = getattr(cnn, operation)

    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return adapter(*args)

    getattr(cnn, operation + "_image").side_effect = delayed
    with ThreadPoolExecutor() as pool:
        future = pool.submit(getattr(service, operation), handle)
        try:
            assert entered.wait(5)
            service.set_mode(handle, c.CNNMode.FIT)
        finally:
            release.set()
        assert future.result(timeout=5) is None


def test_pinned_lazy_backends_share_one_resident_slot_and_scopes_are_private(product, drivers, monkeypatch):
    service, cnn = product
    original_adapter = runtime.AssistantAdapter
    scopes = []

    def capture(*args, scope, **kwargs):
        scopes.append(scope)
        return original_adapter(*args, scope=scope, **kwargs)

    monkeypatch.setattr(runtime, "AssistantAdapter", capture)
    first, second = select(service, png("red")), select(service, png("blue"))
    service.predict(first)
    service.predict(second)
    service.start()
    assert drivers.events == []
    assert service.request_comparison(first).status is S.PENDING
    a = await_state(service, first, COMPARISON)
    service.request_comparison(second)
    b = await_state(service, second, COMPARISON)
    assert a.status is b.status is S.OK
    assert len(a.model_result.scores) == 30 and a.model_result.calibrated is False
    assert a.model_result.score_type is c.ScoreType.LOGIT
    assert [e[0] for e in drivers.events] == ["siglip-new", "siglip-score", "siglip-score"]
    options = drivers.events[0][1]
    assert options["local_files_only"] is True and options["cache"] is not None
    profile = drivers.events[1][1]
    assert profile.profile_id == "siglip2-base-patch16-224-v1"
    assert profile.model.model_id == "google/siglip2-base-patch16-224"
    assert profile.model.model_revision == profile.model.processor_revision == profile.tokenizer_revision == (
        "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
    )
    assert profile.device == "cuda:0" and profile.dtype == "float32" and profile.limits["prompt_token_limit"] == 64
    assert len(drivers.events[1][3]) == 30
    service.ask_assistant(first, "Đây là giống chó gì?")
    first_result = await_state(service, first, ASSISTANT)
    assert first_result.status is S.OK
    service.ask_assistant(second, "Siberian Husky có đặc điểm gì?")
    second_result = await_state(service, second, ASSISTANT)
    assert second_result.status is S.OK
    qwen = next(event[1] for event in drivers.events if event[0] == "qwen-new")
    assert sum(event[0] == "qwen-new" for event in drivers.events) == 1
    assert qwen.profile.config_sha256 == "cd2c4c6c6a47c812356cb110e92c85d31d5f0e72f3e080f372b025ad4eb5b531"
    assert qwen.profile.profile_id == "qwen3vl-e14-single-pass-v8"
    assert qwen.profile.model.model_revision == qwen.profile.tokenizer_revision == "89644892e4d85e24eaac8bacfd4f463576704203"
    assert qwen.profile.dtype == "bfloat16" and qwen.profile.device == "cuda:0"
    requests = [event[2] for event in drivers.events if event[0] == "qwen-prepare"]
    assert requests[0].cnn_context.class_id == 24 and requests[1].cnn_context.class_id is c.MISSING
    assert requests[0].image_digest != requests[1].image_digest
    assert scopes[0] is not scopes[1] and scopes[0].retrieval is not scopes[1].retrieval
    for request in requests:
        assert request.eval_ref is c.MISSING and request.allowed_source_ids
        assert request.operation is c.Operation.ATTRIBUTES_AND_VQA
    assert drivers.resource.call_args_list == [call(COMPARISON, 1024), call(ASSISTANT, 1024), call(ASSISTANT, 1024)]
    service.request_comparison(first)
    assert await_state(service, first, COMPARISON).status is S.OK
    names = [event[0] for event in drivers.events]
    assert names[-3:] == ["qwen-close", "siglip-new", "siglip-score"]
    assert service.explain(first) is not None


@pytest.mark.parametrize("question,kb_status", [
    ("Chó Poodle có đặc điểm gì?", c.RetrievalStatus.AMBIGUOUS),
    ("Tra cứu giống Antarctic Border Collie", c.RetrievalStatus.MISS),
    ("Đặc điểm của Amber Cattle Dog là gì?", c.RetrievalStatus.MISS),
    ("Border Collie có cần vận động nhiều không?", None),
    ("Cách chăm sóc Husky?", None),
    ("Tôi muốn hỏi giống nào phù hợp?", None),
])
def test_conflicting_unknown_or_unpublished_lookup_does_not_invoke_model(product, drivers, question, kb_status):
    service, _ = product
    session = select(service)
    service.predict(session)
    service.start()
    service.ask_assistant(session, question)
    answer = await_state(service, session, ASSISTANT)
    assert answer.status is S.DISABLED and answer.controller_response_vi is not c.MISSING
    assert answer.model_result is c.MISSING and not drivers.events
    assert service.view(session).retrieval_status is kb_status


@pytest.mark.parametrize("status", [c.CNNStatus.E7_REJECT, c.CNNStatus.OOD_REJECT])
def test_cnn_reject_blocks_identification_and_observation_gets_no_breed_context(product, drivers, status):
    service, cnn = product
    cnn.status = status
    session = select(service)
    service.predict(session)
    service.start()
    blocked = service.ask_assistant(session, "Chó trong ảnh thuộc giống gì?")
    assert blocked.error.code is c.ErrorCode.POLICY_BLOCKED
    assert service.ask_assistant(session, "Mô tả bộ lông?").status is S.PENDING
    assert await_state(service, session, ASSISTANT).status is S.OK
    request = next(event[2] for event in drivers.events if event[0] == "qwen-prepare")
    assert request.operation is c.Operation.ATTRIBUTES and request.question is None
    assert request.cnn_context.class_id is c.MISSING and request.allowed_source_ids == ()


def test_worker_sleeps_when_idle_and_shutdown_waits_for_native_work(product, drivers, monkeypatch):
    service, _ = product
    run_next = Mock(wraps=service._controller.run_next)
    monkeypatch.setattr(service._controller, "run_next", run_next)
    service.start()
    service.start()
    assert not Event().wait(0.03)
    run_next.assert_not_called()

    original = service._adapters.generate
    entered, release = Event(), Event()

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(service._adapters, "generate", delayed)
    handle = select(service)
    service.predict(handle)
    service.ask_assistant(handle)
    try:
        assert entered.wait(5)
        assert service.shutdown(timeout=0) is False
        assert [e[0] for e in drivers.events] == ["qwen-new", "qwen-prepare"]
        with pytest.raises(KeyError):
            service.view(handle)
    finally:
        release.set()
    assert service.shutdown(timeout=5) is True
    assert [e[0] for e in drivers.events].count("qwen-close") == 1
    with pytest.raises(RuntimeError, match="closed"):
        service.start()


def test_timeout_retains_device_and_admission_queue_then_discards_reply(product, drivers, monkeypatch):
    service, _ = product
    now = [0.0]
    monkeypatch.setattr(service._controller, "_clock", lambda: now[0])
    service._controller._queue_limit = 1
    first, second = select(service), select(service)
    service.predict(first)
    service.predict(second)
    original = service._adapters.classify
    entered, release = Event(), Event()

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(service._adapters, "classify", delayed)
    service.start()
    service.request_comparison(first)
    try:
        assert entered.wait(5)
        now[0] = 30.0
        assert await_state(service, first, COMPARISON).status is S.TIMEOUT
        assert service.ask_assistant(first).status is S.PENDING
        assert service.ask_assistant(second).status is S.BUSY
        assert service.request_comparison(second).status is S.PENDING
        assert service.view(second).session.branch_states[COMPARISON].status is S.PENDING
        assert not drivers.events
        assert service.explain(second) is not None
    finally:
        release.set()
    assert await_state(service, first, ASSISTANT).status is S.OK
    assert await_state(service, second, COMPARISON).status is S.OK
    assert service.view(first).session.branch_states[COMPARISON].status is S.TIMEOUT


@pytest.mark.parametrize("branch", [COMPARISON, ASSISTANT])
def test_oom_quarantines_only_the_failing_backend_until_restart(product, drivers, branch):
    service, _ = product
    session = select(service)
    service.predict(session)
    if branch is ASSISTANT:
        drivers.qwen_failure = BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=True)
        failing, healthy = service.ask_assistant, service.request_comparison
    else:
        drivers.encoder_failure = MemoryError("synthetic OOM")
        failing, healthy = service.request_comparison, service.ask_assistant
    service.start()
    failing(session)
    assert await_state(service, session, branch).status is S.RESOURCE_EXHAUSTED
    failing(session)
    assert await_state(service, session, branch).status is S.UNAVAILABLE
    assert sum(event[0] in ("qwen-new", "siglip-new") for event in drivers.events) == 1
    healthy(session)
    assert await_state(service, session, ASSISTANT if branch is COMPARISON else COMPARISON).status is S.OK
    assert service.view(session).session.cnn_decision.status is c.CNNStatus.ACCEPT
    assert service.explain(session) is not None


def test_qwen_missing_snapshot_fails_closed_and_cnn_stays_usable(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "_check_gpu", Mock())
    service = runtime.create_native_runtime(FixtureCNN(), enable_comparison=False, qwen_model_dir=tmp_path / "absent")
    try:
        session = select(service)
        service.predict(session)
        service.start()
        service.ask_assistant(session)
        assert await_state(service, session, ASSISTANT).status is S.UNAVAILABLE
        assert service.request_comparison(session).status is S.UNAVAILABLE
        assert service.predict(session) is not None
    finally:
        assert service.shutdown(timeout=5)


def test_optional_import_failure_and_transient_gpu_admission(product, drivers):
    service, _ = product
    session = select(service)
    service.predict(session)
    drivers.resource.side_effect = [
        ImportError("fixture missing dependency"),
        BackendFailure(c.ErrorCode.RESOURCE_EXHAUSTED, dispatched=False),
        None,
    ]
    service.start()
    for status in (S.UNAVAILABLE, S.RESOURCE_EXHAUSTED, S.OK):
        service.request_comparison(session)
        assert await_state(service, session, COMPARISON).status is status
    assert [event[0] for event in drivers.events] == ["siglip-new", "siglip-score"]
    assert service.explain(session) is not None


@pytest.mark.parametrize("bf16,available,free,branch,expected", [
    (True, True, 6524, ASSISTANT, None),
    (True, True, 6523, ASSISTANT, c.ErrorCode.RESOURCE_EXHAUSTED),
    (False, True, 10_000, ASSISTANT, c.ErrorCode.MODEL_UNAVAILABLE),
    (True, False, 10_000, COMPARISON, c.ErrorCode.MODEL_UNAVAILABLE),
    (False, True, 3523, COMPARISON, c.ErrorCode.RESOURCE_EXHAUSTED),
    (False, True, 3524, COMPARISON, None),
])
def test_hardware_preflight_uses_real_free_memory_and_native_bf16(monkeypatch, bf16, available, free, branch, expected):
    support = Mock(return_value=bf16)
    select_device = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(is_available=lambda: available, set_device=select_device,
                             get_device_capability=lambda index: (8, 9),
                             is_bf16_supported=support, mem_get_info=lambda index: (free * 1024**2, 24 * 1024**3)),
    ))
    if expected is None:
        runtime._check_gpu(branch, 1024)
    else:
        with pytest.raises(BackendFailure) as error:
            runtime._check_gpu(branch, 1024)
        assert error.value.code is expected and not error.value.dispatched
    if available:
        select_device.assert_called_once_with(0)
    else:
        select_device.assert_not_called()
    if branch is ASSISTANT:
        support.assert_called_once_with(including_emulation=False)


def test_tampered_profile_configuration_disables_only_its_binding(product, drivers, monkeypatch):
    read = runtime._read_asset

    def tamper(root, relative):
        raw = read(root, relative)
        if relative.endswith("e12a_siglip2_name.yaml"):
            return raw.replace(b"float32", b"float16")
        return raw

    monkeypatch.setattr(runtime, "_read_asset", tamper)
    service = runtime.create_native_runtime(FixtureCNN())
    try:
        session = select(service)
        service.predict(session)
        assert service.request_comparison(session).status is S.UNAVAILABLE
        assert service.view(session).session.cnn_decision.status is c.CNNStatus.ACCEPT
        assert not drivers.events
    finally:
        assert service.shutdown()


def test_upload_path_and_metadata_tripwires(product, drivers, monkeypatch, tmp_path):
    service, cnn = product
    session = service.create_session()
    sample = png(metadata="synthetic protected annotations")
    real_open = Image.open

    def upload_only(source, *args, **kwargs):
        assert isinstance(source, BytesIO)
        return real_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", upload_only)
    for scope in ("official-test", "scorer-only", "../outside-approved"):
        path = tmp_path / scope / "dog.png"
        assert not service.set_image(session, path)
        assert not service.set_image(session, str(path))
    cnn.predict_image.assert_not_called()
    assert service.ask_assistant(session).status is S.DISABLED
    assert not drivers.events
    assert service.set_image(session, sample)
    service.predict(session)
    service.start()
    service.ask_assistant(session, "Mô tả ảnh này")
    assert await_state(service, session, ASSISTANT).status is S.OK
    req = next(event[2] for event in drivers.events if event[0] == "qwen-prepare")
    assert req.image.pixels == bytes((255, 0, 0)) * 20
    assert "synthetic protected annotations" not in repr(req)


def test_import_is_inert_without_torch_transformers_or_gradio():
    code = """
import sys
from importlib.abc import MetaPathFinder

class Guard(MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"torch", "transformers", "gradio", "PIL", "huggingface_hub"}:
            raise RuntimeError(fullname)

sys.meta_path.insert(0, Guard())
from app.vlm_runtime import create_native_runtime
assert "app.inference_service" not in sys.modules
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)



def test_native_loaders_use_pinned_local_paths_with_network_tripwire(monkeypatch, tmp_path):
    denied = Mock(side_effect=AssertionError("network forbidden on the native load path"))
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket, "getaddrinfo", denied)
    torch = SimpleNamespace(
        version=SimpleNamespace(cuda="12.8"), float32=object(), float16=object(), bfloat16=object(),
        OutOfMemoryError=MemoryError,
        cuda=SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda **kw: True,
            mem_get_info=lambda _: (20 * 1024**3, 24 * 1024**3), synchronize=Mock(), is_initialized=lambda: False,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(metadata, "version", lambda name: qwen_backend.NATIVE_VERSIONS[name])
    root = ROOT.resolve()
    adapters = runtime._NativeAdapters(tmp_path, 0)
    mapping = c.decode_canonical_mapping(
        (root / "data/metadata/class_mapping.json").read_bytes(), expected_sha256=runtime._MAPPING_SHA256,
    )
    comparison = runtime._load_comparison(root, mapping, adapters)
    assistant, _ = runtime._load_assistant(root, mapping, adapters)
    sig_profile = comparison.profile
    snap = tmp_path / "models--google--siglip2-base-patch16-224" / "snapshots" / sig_profile.model.model_revision
    snap.mkdir(parents=True)
    hub = Mock(return_value=str(snap))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=hub))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", SimpleNamespace(LocalEntryNotFoundError=FileNotFoundError))
    siglip_weights = Mock()
    siglip_weights.to.return_value = siglip_weights
    qwen_model = type("Qwen3VLForConditionalGeneration", (), {
        "__module__": "transformers.models.qwen3_vl.modeling_qwen3_vl",
        "parameters": lambda self: (),
        "eval": lambda self: self,
    })()
    qwen_tokenizer = type("Qwen2TokenizerFast", (), {})()
    qwen_processor = type("Qwen3VLProcessor", (), {})()
    qwen_processor.tokenizer = qwen_tokenizer
    qwen_processor.image_processor = SimpleNamespace(size={"shortest_edge": 65536, "longest_edge": 262144})
    processor_load = Mock(side_effect=[object(), qwen_processor])
    siglip_load = Mock(return_value=siglip_weights)
    qwen_load = Mock(return_value=qwen_model)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoProcessor=SimpleNamespace(from_pretrained=processor_load),
        AutoModel=SimpleNamespace(from_pretrained=siglip_load),
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=qwen_load),
    ))
    qwen_dir = tmp_path / "qwen"
    qwen_dir.mkdir()
    verify = Mock(return_value=qwen_dir)
    monkeypatch.setattr(qwen_backend, "verify_qwen_snapshot", verify)

    siglip = Siglip2Backend(score_type=c.ScoreType.LOGIT, local_files_only=True)
    siglip._ensure_loaded(sig_profile)
    siglip._ensure_loaded(sig_profile)
    assert hub.call_args_list == [call(
        repo_id=sig_profile.model.model_id, revision=sig_profile.model.model_revision, local_files_only=True,
    )] * 2
    expected = dict(local_files_only=True, trust_remote_code=False)
    assert processor_load.call_args_list[0] == call(str(snap), **expected)
    siglip_load.assert_called_once_with(str(snap), **expected)
    siglip_weights.to.assert_called_once_with(device="cuda:0", dtype=torch.float32)

    qwen = qwen_backend.QwenLocalBackend(qwen_dir, trusted_profile=assistant.profile)
    qwen.preload(profile=assistant.profile)
    qwen.preload(profile=assistant.profile)
    assert verify.call_count == 2
    assert processor_load.call_args_list[-1] == call(
        str(qwen_dir), size=qwen_processor.image_processor.size, **expected,
    )
    qwen_load.assert_called_once_with(
        str(qwen_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
        use_safetensors=True, **expected,
    )
    denied.assert_not_called()

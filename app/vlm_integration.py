"""In-process controller for the two optional VLM branches.

Session handles and CNN tickets belong to server callbacks. The caller binds a
handle to its authenticated UI session and supplies upload bytes. A worker loop
calls run_next(device) outside the UI callback. UI callbacks poll view().
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
import hashlib
from io import BytesIO
import math
import re
from threading import Lock
from time import monotonic
import unicodedata
from uuid import uuid4

from src.vlm import contracts as c
from src.vlm.assistant import AssistantLimits, AssistantScope, BackendFailure
from src.vlm.assistant_knowledge import AssistantKnowledgeClient, BoundAssistantCall, LookupIntent, LookupKind


_NOT_RUN = c.CNNDecisionSnapshot(state=c.CNNState.NOT_RUN, status=None, class_id=None)
_CNN_ERROR = c.CNNDecisionSnapshot(state=c.CNNState.ERROR, status=None, class_id=None)
_DISABLED = c.BranchState(status=c.RuntimeStatus.DISABLED, request_id=None)
_EMPTY_LOOKUP = LookupIntent(LookupKind.NOT_NEEDED)
_IMAGE_QUESTIONS = frozenset({
    "đây là giống chó gì", "ảnh này là giống chó gì", "chó này thuộc giống gì",
    "what breed is this", "what breed is this dog",
})
_OBSERVATION_QUESTIONS = frozenset({
    "mô tả ảnh", "mô tả ảnh này", "mô tả con vật trong ảnh", "ảnh có gì",
    "tai trông như thế nào", "lông màu gì", "đuôi trông như thế nào",
    "describe the image", "describe this image", "what can you see",
})
_NAMED_LOOKUP = re.compile(r"(?:tra cứu giống|look up breed) ([\w -]+)")
_OBSERVATION_BLOCK = "Ở chế độ này, trợ lý chỉ mô tả dấu hiệu nhìn thấy trong ảnh và không xác định giống."
_E7_NOTICE = "CNN chưa đủ tự tin. Xếp hạng VLM chỉ để tham khảo."
_KB_RESPONSES = {
    c.RetrievalStatus.MISS: "Không tìm thấy giống được hỏi trong kho tri thức đã duyệt.",
    c.RetrievalStatus.AMBIGUOUS: "Tên giống chưa rõ. Vui lòng cung cấp tên cụ thể hơn.",
    c.RetrievalStatus.PARTIAL_HIT: "Kho tri thức chỉ tìm thấy một phần yêu cầu. Vui lòng làm rõ tên giống.",
    c.RetrievalStatus.RETRIEVAL_ERROR: "Hiện không thể tra cứu kho tri thức giống chó.",
}
_FAILURES = {
    c.RuntimeStatus.TIMEOUT: (c.ErrorCode.TIMEOUT, "Yêu cầu VLM đã hết thời gian xử lý.", True),
    c.RuntimeStatus.INVALID_OUTPUT: (c.ErrorCode.INVALID_OUTPUT, "Kết quả VLM không hợp lệ.", False),
    c.RuntimeStatus.RESOURCE_EXHAUSTED: (
        c.ErrorCode.RESOURCE_EXHAUSTED, "Không đủ tài nguyên để chạy VLM.", True,
    ),
    c.RuntimeStatus.UNAVAILABLE: (c.ErrorCode.MODEL_UNAVAILABLE, "Nhánh VLM hiện chưa khả dụng.", True),
}


def _normalized_question(question: str) -> str:
    return " ".join(unicodedata.normalize("NFC", question).casefold().split()).rstrip("?.! ")


def _default_observation(question: str) -> bool:
    return _normalized_question(question) in _OBSERVATION_QUESTIONS


def _default_lookup(question: str) -> LookupIntent:
    normalized = _normalized_question(question)
    if normalized in _IMAGE_QUESTIONS:
        return LookupIntent(LookupKind.IMAGE_ONLY)
    named = _NAMED_LOOKUP.fullmatch(normalized)
    if named is not None and any(char.isalnum() for char in named[1]):
        return LookupIntent(LookupKind.NAMED_BREEDS, (named[1],))
    if re.search(r"\b(?:giống|breeds?)\b", normalized):
        return LookupIntent(LookupKind.UNRESOLVED)
    return _EMPTY_LOOKUP


def _decode_upload(raw: bytes) -> c.ValidatedRgb:
    # Keep upload limits and RGB conversion consistent with InferenceService.
    # A byte-only boundary prevents path traversal, file rereads and metadata in jobs.
    if type(raw) is not bytes or not 0 < len(raw) <= 10 * 1024 * 1024:
        raise c.ContractError("expected bounded upload bytes")
    from PIL import Image

    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if not 0 < image.width * image.height <= 25_000_000:
                raise c.ContractError("invalid image dimensions")
            rgb = image.convert("RGB")
            return c.ValidatedRgb(
                pixels=rgb.tobytes(), width=rgb.width, height=rgb.height,
                image_digest=hashlib.sha256(raw).hexdigest(),
            )
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise c.ContractError("invalid JPEG, PNG or WebP upload") from exc


def _device_key(device: str) -> str:
    # torch's bare CUDA device refers to the default device in the development worker.
    device = device.lower()
    if device == "cuda":
        return "cuda:0"
    ordinal = device.removeprefix("cuda:")
    return f"cuda:{int(ordinal)}" if device.startswith("cuda:") and ordinal.isdecimal() else device


def _state(
    status: c.RuntimeStatus, request_id: str | None, *,
    reason: c.ErrorCode | None = None, message: str | None = None,
) -> c.BranchState:
    if status in _FAILURES:
        code, default_message, retryable = _FAILURES[status]
        error = c.ErrorInfo(code=code, message_vi=default_message, retryable=retryable)
    elif reason is not None and message is not None:
        error = c.ErrorInfo(code=reason, message_vi=message, retryable=False)
    else:
        error = c.MISSING
    return c.BranchState(
        status=status, request_id=request_id, error=error,
        controller_response_vi=message if message is not None else c.MISSING,
    )


@dataclass(frozen=True, slots=True)
class ComparisonBinding:
    profile: c.ApprovedProfile
    prompts: c.PromptSnapshot
    adapter: c.ZeroShotClassifier
    timeout_ms: float


@dataclass(frozen=True, slots=True)
class AssistantBinding:
    profile: c.ApprovedProfile
    knowledge: AssistantKnowledgeClient
    adapter_for_scope: Callable[[AssistantScope], c.GenerativeAssistant]


class SessionHandle:
    """Opaque server-side capability. Never reconstruct it from client data."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class CNNInput:
    image: c.ValidatedRgb
    mode: c.CNNMode


class ComparisonAssessment(str, Enum):
    AGREEMENT = "agreement"
    DISAGREEMENT = "disagreement"
    REFERENCE_ONLY = "reference_only"


@dataclass(frozen=True, slots=True)
class IntegrationView:
    """Server-side view for projecting the allowed fields in UI callbacks."""

    session: c.SessionState
    comparison: ComparisonAssessment | None
    retrieval_status: c.RetrievalStatus | None
    cnn_notice_vi: str | None


class PublishDisposition(str, Enum):
    PUBLISHED = "published"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class _Work:
    handle: SessionHandle
    request: c.BranchRequest
    image: c.ValidatedRgb
    device: str
    deadline: float
    question: str | None


@dataclass(slots=True)
class _Session:
    session_id: str = field(default_factory=lambda: uuid4().hex)
    revision: int = 0
    mode: c.CNNMode = c.CNNMode.STANDARD
    image: c.ValidatedRgb | None = None
    upload: object | None = None
    cnn: c.CNNDecisionSnapshot = _NOT_RUN
    cnn_input: CNNInput | None = None
    states: dict[c.Branch, c.BranchState] = field(default_factory=lambda: dict.fromkeys(c.Branch, _DISABLED))
    requests: dict[c.Branch, _Work] = field(default_factory=dict)
    comparison: ComparisonAssessment | None = None
    retrieval_status: c.RetrievalStatus | None = None


def _identity(request: c.BranchRequest | c.WorkerJob) -> dict:
    return dict(
        request_id=request.request_id, session_id=request.session_id, image_digest=request.image_digest,
        revision=request.revision, cnn_mode=request.cnn_mode, branch=request.branch,
        profile_id=request.profile_id, schema_version=request.schema_version,
    )


class IntegrationController:
    def __init__(
        self, *, mapping: c.CanonicalMapping, comparison: ComparisonBinding | None = None,
        assistant: AssistantBinding | None = None, queue_limit: int = 2,
        clock: Callable[[], float] = monotonic,
        lookup_intent: Callable[[str], LookupIntent | str] = _default_lookup,
        observation_intent: Callable[[str], bool] = _default_observation,
        worker: Callable[[c.WorkerJob], c.WorkerReply] | None = None,
    ) -> None:
        """Configure at most one trusted profile per branch.

        queue_limit bounds waiting jobs per branch and device. run_next() claims
        one job across both branches for the device. The optional worker seam
        receives only Contract 05 jobs and replaces in-process adapter execution.
        It returns only once the job has stopped using the device. Intent
        callbacks are trusted server functions. A lookup may return a fixed
        controller message when the verified knowledge scope cannot answer.
        """
        if type(mapping) is not c.CanonicalMapping or type(queue_limit) is not int or queue_limit < 1:
            raise ValueError("a validated mapping and positive queue limit are required")
        if comparison is not None:
            if comparison.prompts.data.mapping_sha256 != mapping.mapping_sha256:
                raise c.ContractError("comparison mapping mismatch", c.ErrorCode.MAPPING_MISMATCH)
            if not math.isfinite(comparison.timeout_ms) or comparison.timeout_ms <= 0:
                raise ValueError("comparison timeout must be positive and finite")
        self._mapping = mapping
        self._comparison = comparison
        self._assistant = assistant
        self._limits = AssistantLimits.from_profile(assistant.profile) if assistant is not None else None
        self._profiles = {
            branch: binding.profile for branch, binding in (
                (c.Branch.COMPARISON, comparison), (c.Branch.ASSISTANT, assistant),
            ) if binding is not None
        }
        self._queue_limit = queue_limit
        self._clock = clock
        self._lookup_intent = lookup_intent
        self._observation_intent = observation_intent
        self._worker = worker
        self._lock = Lock()
        self._sessions: dict[SessionHandle, _Session] = {}
        self._queue: list[_Work] = []
        self._running_devices: set[str] = set()

    def create_session(self) -> SessionHandle:
        handle = SessionHandle()
        with self._lock:
            self._sessions[handle] = _Session()
        return handle

    def close_session(self, handle: SessionHandle) -> None:
        with self._lock:
            session = self._sessions.pop(handle, None)
            if session is not None:
                self._invalidate(session)

    def clear(self, handle: SessionHandle) -> None:
        with self._lock:
            session = self._sessions[handle]
            session.image = session.upload = None
            self._invalidate(session)

    def set_image(self, handle: SessionHandle, raw: bytes) -> bool:
        """Replace the selection. Return false for invalid or superseded uploads."""
        upload = object()
        with self._lock:
            session = self._sessions[handle]
            session.image, session.upload = None, upload
            self._invalidate(session)
        image, failure = None, None
        try:
            image = _decode_upload(raw)
        except c.ContractError:
            failure = self._invalid_input(None, "Ảnh tải lên không hợp lệ.")
        except MemoryError:
            failure = _state(c.RuntimeStatus.RESOURCE_EXHAUSTED, None)
        with self._lock:
            if self._sessions.get(handle) is not session or session.upload is not upload:
                return False
            session.upload = None
            session.image = image
            if failure is not None:
                session.states = dict.fromkeys(c.Branch, failure)
            return image is not None

    def set_mode(self, handle: SessionHandle, mode: c.CNNMode) -> None:
        if type(mode) is not c.CNNMode:
            raise c.ContractError("invalid CNN mode")
        with self._lock:
            session = self._sessions[handle]
            if session.mode is not mode:
                session.mode = mode
                self._invalidate(session)

    def begin_cnn(self, handle: SessionHandle) -> CNNInput:
        """Acquire the input for the unchanged CNN service, before calling it outside the lock."""
        with self._lock:
            session = self._sessions[handle]
            if session.image is None:
                raise c.ContractError("CNN requires a validated image")
            self._invalidate(session)
            session.cnn_input = CNNInput(session.image, session.mode)
            return session.cnn_input

    def complete_cnn(self, handle: SessionHandle, ticket: CNNInput, prediction: Mapping | None) -> bool:
        """Bind the server CNN result once. None represents a service error."""
        return self.publish_cnn_result(handle, ticket, prediction) is not None

    def publish_cnn_result(
        self, handle: SessionHandle, ticket: CNNInput, prediction: Mapping | None,
    ) -> int | None:
        """Return the committed revision for delivery by the server callback."""
        with self._lock:
            session = self._sessions.get(handle)
            if session is None or session.cnn_input is None or session.cnn_input is not ticket:
                return None
            decision = _CNN_ERROR
            if prediction is not None:
                if prediction.get("image_digest") != ticket.image.image_digest or prediction.get("mode") != ticket.mode.value:
                    return None
                try:
                    status = c.CNNStatus(prediction.get("status"))
                    decision = c.CNNDecisionSnapshot(
                        state=c.CNNState.DECIDED, status=status, class_id=prediction.get("class_id"),
                    )
                except ValueError:
                    # Invalid upstream output is an ordinary CNN error for this image.
                    decision = _CNN_ERROR
            self._invalidate(session)
            session.cnn = decision
            return session.revision

    def cnn_preview_input(self, handle: SessionHandle) -> tuple[CNNInput, int] | None:
        with self._lock:
            session = self._sessions.get(handle)
            if session is None or session.image is None:
                return None
            return CNNInput(session.image, session.mode), session.revision

    def owns_cnn_ticket(self, handle: SessionHandle, ticket: CNNInput) -> bool:
        with self._lock:
            session = self._sessions.get(handle)
            return session is not None and session.cnn_input is ticket

    def cnn_explanation_input(self, handle: SessionHandle) -> tuple[CNNInput, c.CNNDecisionSnapshot, int]:
        """Capture the current CNN inputs for an explanation outside the lock."""
        with self._lock:
            session = self._sessions[handle]
            if session.image is None or session.cnn.state is not c.CNNState.DECIDED:
                raise c.ContractError("an explanation requires a current CNN decision")
            return CNNInput(session.image, session.mode), session.cnn, session.revision

    def is_current(self, handle: SessionHandle, revision: int) -> bool:
        with self._lock:
            session = self._sessions.get(handle)
            return session is not None and session.revision == revision

    def view(self, handle: SessionHandle) -> IntegrationView:
        with self._lock:
            session = self._sessions[handle]
            self._expire_session(session, self._clock())
            state = c.SessionState(
                session_id=session.session_id, revision=session.revision,
                image_digest=session.image.image_digest if session.image is not None else None,
                cnn_mode=session.mode, cnn_decision=session.cnn,
                latest_request_ids={branch: value.request_id for branch, value in session.states.items()},
                selected_profile_ids={
                    branch: self._profiles[branch].profile_id if branch in self._profiles else None
                    for branch in c.Branch
                },
                branch_states=session.states,
            )
            notice = {
                c.CNNState.NOT_RUN: "CNN chưa chạy cho ảnh hiện tại.",
                c.CNNState.ERROR: "CNN không xử lý được ảnh hiện tại.",
            }.get(session.cnn.state)
            return IntegrationView(state, session.comparison, session.retrieval_status, notice)

    def request_comparison(self, handle: SessionHandle) -> c.BranchState:
        """Explicit opt-in for Comparison."""
        return self._submit(handle, c.Branch.COMPARISON, None)

    def ask_assistant(self, handle: SessionHandle, question: str | None = None) -> c.BranchState:
        """None requests controlled visual attributes without VQA."""
        return self._submit(handle, c.Branch.ASSISTANT, question)

    @staticmethod
    def _invalid_input(request_id: str | None, message: str) -> c.BranchState:
        return _state(c.RuntimeStatus.DISABLED, request_id, reason=c.ErrorCode.INVALID_INPUT, message=message)

    def _remove(self, session: _Session, branch: c.Branch) -> None:
        work = session.requests.pop(branch, None)
        if work is not None:
            self._queue[:] = [item for item in self._queue if item is not work]

    def _invalidate(self, session: _Session) -> None:
        for branch in c.Branch:
            self._remove(session, branch)
            session.states[branch] = _DISABLED
        session.revision += 1
        session.cnn, session.cnn_input = _NOT_RUN, None
        session.comparison = session.retrieval_status = None

    def _expire_session(self, session: _Session, now: float) -> None:
        for branch, work in tuple(session.requests.items()):
            if now >= work.deadline:
                self._remove(session, branch)
                session.states[branch] = _state(c.RuntimeStatus.TIMEOUT, work.request.request_id)

    def _expire_all(self, now: float) -> None:
        for session in self._sessions.values():
            self._expire_session(session, now)

    def _preflight(
        self, session: _Session, branch: c.Branch, request_id: str, question: str | None,
    ) -> c.BranchState | None:
        if session.image is None:
            return self._invalid_input(request_id, "Vui lòng tải ảnh hợp lệ trước.")
        if branch is c.Branch.COMPARISON:
            if session.cnn.status not in (c.CNNStatus.ACCEPT, c.CNNStatus.E7_REJECT):
                message = "Cần kết quả CNN hiện hành để đối chiếu."
                if session.cnn.status is c.CNNStatus.OOD_REJECT:
                    message = "CNN xác định ảnh ngoài phạm vi. Không công bố xếp hạng giống."
                return _state(c.RuntimeStatus.DISABLED, request_id, reason=c.ErrorCode.POLICY_BLOCKED, message=message)
        elif question is not None:
            if type(question) is not str:
                return self._invalid_input(request_id, "Câu hỏi không hợp lệ.")
            max_chars = self._limits.max_question_chars if self._limits is not None else 2000
            if len(question) > max_chars:
                return self._invalid_input(request_id, "Câu hỏi vượt giới hạn của trợ lý.")
            if not question.strip() or any(
                unicodedata.category(char) in {"Cc", "Cf", "Cs"} and char not in "\t\n\r" for char in question
            ):
                return self._invalid_input(request_id, "Câu hỏi không hợp lệ.")
            if session.cnn.status is not c.CNNStatus.ACCEPT and not self._observation_intent(question):
                return _state(
                    c.RuntimeStatus.DISABLED, request_id, reason=c.ErrorCode.POLICY_BLOCKED, message=_OBSERVATION_BLOCK,
                )
        if branch not in self._profiles:
            return _state(c.RuntimeStatus.UNAVAILABLE, request_id)
        if branch is c.Branch.ASSISTANT:
            assert self._limits is not None
            if session.image.width * session.image.height > self._limits.max_image_pixels:
                return self._invalid_input(request_id, "Ảnh vượt giới hạn của trợ lý.")
        return None

    def _submit(self, handle: SessionHandle, branch: c.Branch, question: str | None) -> c.BranchState:
        with self._lock:
            now = self._clock()
            self._expire_all(now)
            session = self._sessions[handle]
            self._remove(session, branch)
            if branch is c.Branch.COMPARISON:
                session.comparison = None
            else:
                session.retrieval_status = None
            request_id = uuid4().hex
            state = self._preflight(session, branch, request_id, question)
            if state is None:
                state = self._enqueue(handle, session, branch, request_id, question, now)
            session.states[branch] = state
            return state

    def _enqueue(
        self, handle: SessionHandle, session: _Session, branch: c.Branch,
        request_id: str, question: str | None, now: float,
    ) -> c.BranchState:
        profile = self._profiles[branch]
        device = _device_key(profile.device)
        queued = sum(work.device == device and work.request.branch is branch for work in self._queue)
        if queued >= self._queue_limit:
            return _state(c.RuntimeStatus.BUSY, request_id, message="Hàng đợi của nhánh VLM đã đầy.")
        if branch is c.Branch.COMPARISON:
            assert self._comparison is not None
            timeout_ms = self._comparison.timeout_ms
        else:
            assert self._limits is not None
            timeout_ms = self._limits.timeout_ms
        assert session.image is not None
        request = c.BranchRequest(
            request_id=request_id, session_id=session.session_id, image_digest=session.image.image_digest,
            revision=session.revision, cnn_mode=session.mode, cnn_decision=session.cnn, branch=branch,
            profile_id=profile.profile_id, remaining_budget_ms=timeout_ms,
        )
        work = _Work(handle, request, session.image, device, now + timeout_ms / 1000, question)
        session.requests[branch] = work
        self._queue.append(work)
        return _state(c.RuntimeStatus.PENDING, request_id)

    def run_next(self, device: str) -> PublishDisposition | None:
        """Run one job in the calling worker thread. None means no job was claimed."""
        device = _device_key(device)
        with self._lock:
            self._expire_all(self._clock())
            if device in self._running_devices:
                return None
            work = next((item for item in self._queue if item.device == device), None)
            if work is None:
                return None
            self._queue.remove(work)
            request = work.request
            self._sessions[work.handle].states[request.branch] = _state(c.RuntimeStatus.RUNNING, request.request_id)
            self._running_devices.add(device)
        try:
            return self._run(work)
        finally:
            # Timeout and invalidation remove publication rights, not physical execution.
            with self._lock:
                self._running_devices.remove(device)

    def _current(self, work: _Work, now: float) -> _Session | None:
        request = work.request
        session = self._sessions.get(work.handle)
        if session is None:
            return None
        self._expire_session(session, now)
        if (session.requests.get(request.branch) is not work
                or session.states[request.branch].request_id != request.request_id
                or session.session_id != request.session_id or session.image is not work.image
                or work.image.image_digest != request.image_digest or session.revision != request.revision
                or session.mode is not request.cnn_mode or session.cnn != request.cnn_decision
                or self._profiles[request.branch].profile_id != request.profile_id):
            return None
        return session

    def _bind_assistant(self, work: _Work) -> BoundAssistantCall | str:
        assert self._assistant is not None
        status = work.request.cnn_decision.status
        question = work.question if status is c.CNNStatus.ACCEPT else None
        if question is not None and self._observation_intent(question):
            question = None
        intent = self._lookup_intent(question) if question is not None else _EMPTY_LOOKUP
        if type(intent) is str:
            return intent
        if type(intent) is not LookupIntent or intent.explicit_class_ids:
            raise c.ContractError("lookup requires server-confirmed question spans")
        if intent.kind is LookupKind.UNRESOLVED:
            return "Vui lòng cung cấp tên giống cụ thể để tra cứu."

        cnn_context = None if status is None else c.AllowedCNNContext(status=status)
        if intent.kind is LookupKind.IMAGE_ONLY:
            class_id = work.request.cnn_decision.class_id
            assert class_id is not None
            cnn_context = c.AllowedCNNContext(
                status=c.CNNStatus.ACCEPT, class_id=class_id, canonical_name=self._mapping.names[class_id],
            )
        return self._assistant.knowledge.bind(
            image=work.image, operation=c.Operation.ATTRIBUTES if question is None else c.Operation.ATTRIBUTES_AND_VQA,
            question=question, intent=intent, use_kb=intent.kind is not LookupKind.NOT_NEEDED,
            policy_mode=c.PolicyMode.BREED_CONTEXT_ALLOWED if question is not None
            else c.PolicyMode.OBSERVATION_ONLY,
            cnn_context=cnn_context,
        )

    def _run(self, work: _Work) -> PublishDisposition:
        request = work.request
        profile = self._profiles[request.branch]
        bound = None
        retrieval_status = None
        try:
            if request.branch is c.Branch.COMPARISON:
                assert self._comparison is not None
                prompts = self._comparison.prompts
                payload = c.ZeroShotRequest(
                    image=work.image, image_digest=request.image_digest, profile_id=profile.profile_id,
                    mapping_sha256=self._mapping.mapping_sha256, prompt_bank_sha256=prompts.prompt_bank_sha256,
                )
                c.validate_zero_shot_request(payload, profile=profile, prompts=prompts)
            else:
                route = self._bind_assistant(work)
                if isinstance(route, str):
                    return self._finish(work, _state(c.RuntimeStatus.DISABLED, request.request_id, message=route))
                bound = route
                payload = bound.request
                retrieval_status = payload.context_provenance.retrieval_status
                if retrieval_status in _KB_RESPONSES:
                    status = (c.RuntimeStatus.UNAVAILABLE if retrieval_status is c.RetrievalStatus.RETRIEVAL_ERROR
                              else c.RuntimeStatus.DISABLED)
                    return self._finish(
                        work, _state(status, request.request_id, message=_KB_RESPONSES[retrieval_status]),
                        retrieval_status=retrieval_status,
                    )
            with self._lock:
                now = self._clock()
                if self._current(work, now) is None:
                    return PublishDisposition.STALE
                job = c.WorkerJob(
                    **_identity(request), payload=payload, remaining_budget_ms=(work.deadline - now) * 1000,
                )
            reply = self._worker(job) if self._worker is not None else self._invoke_local(job, profile, bound)
        except Exception as exc:
            return self._finish(
                work, _state(self._failure_status(exc), request.request_id), retrieval_status=retrieval_status,
            )
        return self._publish(work, job, reply, profile, bound, retrieval_status)

    def _invoke_local(
        self, job: c.WorkerJob, profile: c.ApprovedProfile, bound: BoundAssistantCall | None,
    ) -> c.WorkerReply:
        if bound is None:
            assert self._comparison is not None
            result = self._comparison.adapter.classify(job.payload, profile=profile, prompts=self._comparison.prompts)
        else:
            assert self._assistant is not None
            result = self._assistant.adapter_for_scope(bound.scope).execute(job.payload, profile=profile)
        try:
            return c.WorkerReply(**_identity(job), result=result)
        except c.ContractError as exc:
            raise c.ContractError("local adapter returned an invalid envelope", c.ErrorCode.INVALID_OUTPUT) from exc

    @staticmethod
    def _failure_status(exc: Exception) -> c.RuntimeStatus:
        code = exc.code if isinstance(exc, (c.ContractError, BackendFailure)) else None
        if isinstance(exc, TimeoutError) or code is c.ErrorCode.TIMEOUT:
            return c.RuntimeStatus.TIMEOUT
        if (isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError"
                or code is c.ErrorCode.RESOURCE_EXHAUSTED):
            return c.RuntimeStatus.RESOURCE_EXHAUSTED
        if code in (c.ErrorCode.INVALID_OUTPUT, c.ErrorCode.HASH_MISMATCH, c.ErrorCode.MAPPING_MISMATCH):
            return c.RuntimeStatus.INVALID_OUTPUT
        return c.RuntimeStatus.UNAVAILABLE

    def _finish(
        self, work: _Work, state: c.BranchState, *, retrieval_status: c.RetrievalStatus | None = None,
    ) -> PublishDisposition:
        with self._lock:
            session = self._current(work, self._clock())
            if session is None:
                return PublishDisposition.STALE
            self._store(session, work.request.branch, state, retrieval_status)
            return PublishDisposition.PUBLISHED

    def _store(
        self, session: _Session, branch: c.Branch, state: c.BranchState, retrieval_status: c.RetrievalStatus | None,
    ) -> None:
        self._remove(session, branch)
        session.states[branch] = state
        if branch is c.Branch.ASSISTANT:
            session.retrieval_status = retrieval_status

    def _publish(
        self, work: _Work, job: c.WorkerJob, reply: object, profile: c.ApprovedProfile,
        bound: BoundAssistantCall | None, retrieval_status: c.RetrievalStatus | None,
    ) -> PublishDisposition:
        with self._lock:
            session = self._current(work, self._clock())
            if session is None:
                return PublishDisposition.STALE
            if type(reply) is c.WorkerReply:
                try:
                    c.validate_worker_identity(job, reply)
                except c.ContractError:
                    return PublishDisposition.STALE
            assessment = None
            try:
                if type(reply) is not c.WorkerReply:
                    raise c.ContractError("worker reply envelope required", c.ErrorCode.INVALID_OUTPUT)
                validated = c.decode_record(c.encode_record(reply), c.WorkerReply)
                result = validated.result
                self._validate_result(result, job.payload, profile, bound)
                status = c.RuntimeStatus(result.status.value)
                if status is c.RuntimeStatus.OK:
                    message = c.MISSING
                    if job.branch is c.Branch.COMPARISON:
                        if session.cnn.status is c.CNNStatus.E7_REJECT:
                            assessment, message = ComparisonAssessment.REFERENCE_ONLY, _E7_NOTICE
                        else:
                            assessment = (ComparisonAssessment.AGREEMENT if result.top1_class_id == session.cnn.class_id
                                          else ComparisonAssessment.DISAGREEMENT)
                    state = c.BranchState(
                        status=status, request_id=job.request_id, model_result=result, controller_response_vi=message,
                    )
                else:
                    state = _state(status, job.request_id)
            except (ValueError, TypeError, AttributeError, OverflowError):
                state = _state(c.RuntimeStatus.INVALID_OUTPUT, job.request_id)
            if self._current(work, self._clock()) is None:
                return PublishDisposition.STALE
            self._store(session, job.branch, state, retrieval_status)
            if job.branch is c.Branch.COMPARISON:
                session.comparison = assessment
            return PublishDisposition.PUBLISHED

    def _validate_result(
        self, result: c.ZeroShotResult | c.AssistantResult, payload: c.ZeroShotRequest | c.AssistantRequest,
        profile: c.ApprovedProfile, bound: BoundAssistantCall | None,
    ) -> None:
        if bound is None:
            assert self._comparison is not None
            c.validate_zero_shot_result(result, request=payload, profile=profile, prompts=self._comparison.prompts)
            return
        assert self._limits is not None
        c.validate_assistant_result(
            result, request=payload, profile=profile, policy_mode=bound.scope.policy_mode,
            mapping=self._mapping, retrieval=bound.retrieval,
        )
        if result.status is c.BranchOutcome.OK:
            generated = result.generated
            if any(len(value) > self._limits.max_answer_chars
                   for value in (generated.answer_vi, generated.abstention_reason) if value is not None):
                raise c.ContractError("assistant answer exceeds profile limit", c.ErrorCode.INVALID_OUTPUT)

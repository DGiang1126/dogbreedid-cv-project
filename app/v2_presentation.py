"""Vietnamese projections of the already validated runtime results."""
from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from typing import TYPE_CHECKING

from app.gradio_app import format_prediction
from app.vlm_integration import ComparisonAssessment, IntegrationView
from src.vlm import contracts as c

if TYPE_CHECKING:
    from PIL.Image import Image

    from app.vlm_runtime import NativeRuntime


_RUNTIME = dict(zip(c.RuntimeStatus, (
    "Chưa chạy", "Đang chờ", "Đang xử lý", "Đã có kết quả", "Hàng đợi đã đầy",
    "Chưa khả dụng", "Hết thời gian", "Đầu ra không hợp lệ", "Không đủ tài nguyên",
), strict=True))
_RETRIEVAL = {
    c.RetrievalStatus.NOT_APPLICABLE: "Không dùng KB",
    c.RetrievalStatus.HIT: "Đã tìm thấy trong KB",
    c.RetrievalStatus.PARTIAL_HIT: "Chỉ tìm thấy một phần",
    c.RetrievalStatus.MISS: "Không tìm thấy trong KB",
    c.RetrievalStatus.AMBIGUOUS: "Tên giống chưa rõ",
    c.RetrievalStatus.RETRIEVAL_ERROR: "Không tra cứu được KB",
}
_ASSESSMENT = {
    ComparisonAssessment.AGREEMENT: "Đồng thuận Top-1 với CNN",
    ComparisonAssessment.DISAGREEMENT: "Bất đồng Top-1 với CNN",
    ComparisonAssessment.REFERENCE_ONLY: "Xếp hạng tham khảo",
}
_ATTRIBUTE = {
    "ear_position": "Dáng tai", "ear_shape": "Hình tai", "coat_color": "Màu lông", "coat_length": "Độ dài lông",
    "coat_texture": "Kiểu lông", "muzzle_length": "Độ dài mõm", "tail_shape": "Dáng đuôi", "body_build": "Dáng thân",
}
_VISIBLE = {
    c.Visibility.UNKNOWN: "Chưa xác định", c.Visibility.NOT_VISIBLE: "Không nhìn thấy",
    c.Visibility.NOT_APPLICABLE: "Không áp dụng",
}
_VALUE = {
    "erect": "Dựng", "semi_erect": "Nửa dựng", "dropped": "Cụp", "triangular": "Tam giác", "rounded": "Tròn",
    "elongated": "Thuôn dài", "black": "Đen", "white": "Trắng", "gray": "Xám", "brown": "Nâu", "tan": "Nâu vàng",
    "cream": "Kem", "red": "Đỏ", "golden": "Vàng", "short": "Ngắn", "medium": "Vừa", "long": "Dài",
    "straight": "Thẳng", "wavy": "Gợn sóng", "curly": "Xoăn", "wiry": "Cứng",
    "curved": "Cong", "curled": "Cuộn", "slender": "Thon", "stocky": "Chắc",
}
_UNCERTAINTY = {
    c.Uncertainty.LOW: "Thấp", c.Uncertainty.MEDIUM: "Vừa", c.Uncertainty.HIGH: "Cao",
    c.Uncertainty.UNSPECIFIED: "Chưa xác định",
}


def image_data(image: Image, *, original: bool = False) -> str:
    buffer = BytesIO()
    if original:
        image = image.copy()
        image.thumbnail((1000, 720))
        image.save(buffer, "JPEG", quality=88)
        media = "jpeg"
    else:
        image.save(buffer, "PNG")
        media = "png"
    return f"data:image/{media};base64,{b64encode(buffer.getvalue()).decode('ascii')}"


def cnn_panel(prediction: dict) -> dict:
    status, breed, confidence, latency, top5, _, _ = format_prediction(prediction)
    return {
        "status": status.replace("**", ""), "breed": breed, "confidence": confidence, "latency": latency,
        "top5": list(top5.items()),
    }


def _attribute(item: c.AttributeObservation) -> tuple[str, str]:
    if item.visibility is c.Visibility.OBSERVED:
        values = (item.value,) if isinstance(item.value, str) else item.value
        return _ATTRIBUTE[item.attribute_id], ", ".join(_VALUE[value] for value in values)
    return _ATTRIBUTE[item.attribute_id], _VISIBLE[item.visibility]


def branch_panel(runtime: NativeRuntime, view: IntegrationView, branch: c.Branch) -> dict:
    state = view.session.branch_states[branch]
    result = state.model_result
    data = {
        "status": state.status.value, "label": _RUNTIME[state.status],
        "profile": view.session.selected_profile_ids[branch],
        "notice": (
            state.controller_response_vi if state.controller_response_vi is not c.MISSING
            else state.error.message_vi if state.error is not c.MISSING else None
        ),
    }
    if branch is c.Branch.COMPARISON:
        if isinstance(result, c.ZeroShotResult) and view.session.cnn_decision.status in (
            c.CNNStatus.ACCEPT, c.CNNStatus.E7_REJECT,
        ):
            data.update(
                latency_ms=result.latency_ms,
                top5=[(runtime.canonical_names[key], result.scores[key]) for key in result.top5_class_ids],
                assessment=_ASSESSMENT.get(view.comparison),
            )
        return data

    data["retrieval"] = _RETRIEVAL.get(view.retrieval_status)
    if isinstance(result, c.AssistantResult):
        generated = result.generated
        data.update(
            latency_ms=result.latency_ms, attributes=[_attribute(item) for item in generated.attributes],
            uncertainty=_UNCERTAINTY[generated.uncertainty],
        )
        if (view.session.cnn_decision.status is c.CNNStatus.ACCEPT
                and generated.disposition is not c.Disposition.NOT_APPLICABLE):
            data.update(
                answer=generated.answer_vi, abstention=generated.abstention_reason,
                sources=[{"title": source.title, "url": source.url}
                         for source_id in generated.source_ids
                         if (source := runtime.citation_sources.get(source_id)) is not None],
            )
    return data

"""Lightweight CNN UI contract shared by V1 and the AI process."""

OOD_MESSAGE = ("Ảnh có thể nằm ngoài phạm vi 30 giống chó được hỗ trợ. "
               "Hệ thống không đưa ra kết luận phân loại cho ảnh này.")
MAX_FILE_BYTES = 10 * 1024 * 1024
STANDARD_MODE = "standard"
FIT_MODE = "fit"


class DemoError(Exception):
    """An actionable error which can be shown in the interface."""


def format_prediction(prediction: dict) -> tuple:
    latency = f"{prediction['latency_ms']:.1f} ms"
    if prediction.get("status") == "OOD_REJECT":
        return (f"🚫 **OOD REJECT** · {OOD_MESSAGE}", "", "", latency, {}, None, "")
    if prediction["accepted"]:
        status = "✅ **ACCEPT** · Mô hình đủ tự tin để đưa ra dự đoán."
        breed = prediction["name"]
    else:
        status = "⚠️ **E7 REJECT** · Mô hình chưa đủ tự tin để đưa ra kết luận. Top-5 chỉ để tham khảo."
        breed = "Chưa đủ tự tin để kết luận"
    return (status, breed, f"{prediction['confidence'] * 100:.2f}%",
            latency, prediction["top5"], None, "")

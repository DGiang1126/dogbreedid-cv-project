"""Single-image E4/E6/E7 inference, automatic Energy OOD check and Grad-CAM for the local demo."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.data.transforms import build_transforms
from src.explainability.gradcam import generate_gradcam
from src.inference.predictor import EXPECTED_CHECKPOINT_SHA256, load_e4_model
from src.ood import OOD_REJECT, EnergyOODDetector
from src.selective.threshold import accept_mask, calibrated_predictions

ROOT = Path(__file__).resolve().parents[1]
TEMPERATURE = 0.80246283961825
THRESHOLD = 0.5011672918550012
# Task 07: Energy OOD detector locked on Calibration (outputs/metrics/OOD/energy_threshold.json).
OOD_ENERGY_TEMPERATURE = 1.0
OOD_THRESHOLD = -0.6801182939636002
OOD_ARTIFACT = "outputs/metrics/OOD/energy_threshold.json"
STATUS_ACCEPT = "ACCEPT"
STATUS_E7_REJECT = "E7_REJECT"
STATUS_OOD_REJECT = OOD_REJECT
OOD_MESSAGE = ("Ảnh có thể nằm ngoài phạm vi 30 giống chó được hỗ trợ. "
               "Hệ thống không đưa ra kết luận phân loại cho ảnh này.")
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
STANDARD_MODE = "standard"
FIT_MODE = "fit"
PADDING_RGB = (124, 116, 104)


class DemoError(Exception):
    """An actionable error which can be shown in the interface."""


def _validate_mode(mode: str) -> None:
    if mode not in (STANDARD_MODE, FIT_MODE):
        raise DemoError("Chế độ xử lý ảnh không hợp lệ. Hãy chọn standard hoặc fit.")


def prepare_image(image: Image.Image, mode: str, *, resize: int, crop: int) -> Image.Image:
    """Prepare a validated RGB image for the unchanged E4 transform."""
    _validate_mode(mode)
    if mode == STANDARD_MODE:
        return image

    scale = crop / max(image.size)
    # Clamp the short edge to one pixel for valid images with extreme ratios.
    width, height = (max(1, round(edge * scale)) for edge in image.size)
    fitted = image.resize((width, height), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (resize, resize), PADDING_RGB)
    # Use torchvision's crop origin, then center within that crop. An odd
    # leftover pixel belongs to the right or bottom padding.
    origin = round((resize - crop) / 2)
    canvas.paste(fitted, (origin + (crop - width) // 2, origin + (crop - height) // 2))
    return canvas


def _json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            result = json.load(stream)
    except (OSError, ValueError) as exc:
        raise DemoError(f"Không đọc được dữ liệu cấu hình: {path.name}.") from exc
    if not isinstance(result, dict):
        raise DemoError(f"Dữ liệu cấu hình không hợp lệ: {path.name}.")
    return result


def _artifacts(root: Path) -> tuple[list[str], float, float]:
    mapping = _json(root / "data/metadata/class_mapping.json")
    if set(mapping) != {str(i) for i in range(30)} or any(
        not isinstance(v, str) or not v.strip() for v in mapping.values()
    ) or len(set(mapping.values())) != 30:
        raise DemoError("Bảng tên giống chó không hợp lệ.")
    e6 = _json(root / "outputs/metrics/E6/temperature.json")
    e7 = _json(root / "outputs/metrics/E7/threshold.json")
    if (e6.get("experiment") != "E6" or e6.get("split") != "calibration"
        or e6.get("model_experiment") != "E4" or e6.get("checkpoint_seed") != 42
        or e6.get("temperature") != TEMPERATURE):
        raise DemoError("Thông số hiệu chỉnh E6 không khớp cấu hình đã khóa.")
    if (e7.get("experiment") != "E7" or e7.get("split") != "calibration"
        or e7.get("temperature") != TEMPERATURE or e7.get("threshold") != THRESHOLD
        or e7.get("accept_operator") != ">="):
        raise DemoError("Ngưỡng E7 không khớp cấu hình đã khóa.")
    return [mapping[str(i)] for i in range(30)], TEMPERATURE, THRESHOLD


def _ood_detector(root: Path) -> EnergyOODDetector:
    """Load the locked Energy OOD threshold and refuse anything not selected on Calibration."""
    ood = _json(root / OOD_ARTIFACT)
    if (ood.get("experiment") != "OOD-Energy" or ood.get("split") != "calibration"
            or ood.get("ood_200_used") is not False
            or ood.get("energy_temperature") != OOD_ENERGY_TEMPERATURE
            or ood.get("threshold") != OOD_THRESHOLD
            or ood.get("checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256
            or ood.get("e6_temperature_unchanged") != TEMPERATURE
            or ood.get("e7_threshold_unchanged") != THRESHOLD
            or not str(ood.get("decision_rule", "")).startswith("OOD_REJECT if energy_score > threshold")):
        raise DemoError("Ngưỡng phát hiện ảnh ngoài phạm vi (OOD) không khớp cấu hình đã khóa.")
    return EnergyOODDetector(threshold=OOD_THRESHOLD, temperature=OOD_ENERGY_TEMPERATURE)


def read_image(path: str | Path | None) -> tuple[Image.Image, str]:
    """Validate and decode one JPEG, PNG or WebP without accepting unbounded input."""
    if not path:
        raise DemoError("Vui lòng tải ảnh JPG, PNG hoặc WebP trước.")
    try:
        file = Path(path)
        if not file.is_file():
            raise DemoError("Không tìm thấy ảnh. Vui lòng tải ảnh lên lại.")
        if file.stat().st_size > MAX_FILE_BYTES:
            raise DemoError("Ảnh vượt quá giới hạn 10 MB. Vui lòng chọn ảnh nhỏ hơn.")
        data = file.read_bytes()
        if len(data) > MAX_FILE_BYTES:
            raise DemoError("Ảnh vượt quá giới hạn 10 MB. Vui lòng chọn ảnh nhỏ hơn.")
        import io
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise DemoError("Chỉ hỗ trợ ảnh JPG, PNG hoặc WebP.")
                if image.width < 1 or image.height < 1 or image.width * image.height > MAX_IMAGE_PIXELS:
                    raise DemoError("Kích thước ảnh không hợp lệ hoặc vượt quá 25 triệu điểm ảnh.")
                image.load()
                rgb = image.convert("RGB")
        return rgb, hashlib.sha256(data).hexdigest()
    except DemoError:
        raise
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise DemoError("Không đọc được ảnh. Vui lòng chọn ảnh JPG, PNG hoặc WebP hợp lệ.") from exc


class InferenceService:
    """One loaded model, shared between inference and explanations."""

    def __init__(self, root: Path = ROOT, checkpoint: Path | None = None, device: str = "auto"):
        self.root = Path(root).resolve()
        self.names, self.temperature, self.threshold = _artifacts(self.root)
        self.ood_detector = _ood_detector(self.root)
        if device not in {"auto", "cpu", "cuda"}:
            raise DemoError("Thiết bị phải là auto, cpu hoặc cuda.")
        if device == "cuda" and not torch.cuda.is_available():
            raise DemoError("CUDA không khả dụng. Hãy chọn CPU hoặc kiểm tra PyTorch.")
        self.device = torch.device("cuda" if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else "cpu")
        checkpoint = Path(checkpoint) if checkpoint else self.root / "outputs/checkpoints/E4/seed_42/best.pt"
        try:
            self.model, self.checkpoint_hash = load_e4_model(self.root, checkpoint, self.device)
        except FileNotFoundError as exc:
            raise DemoError("Chưa tìm thấy checkpoint E4. Xem README để đặt đúng tệp best.pt.") from exc
        except Exception as exc:
            raise DemoError("Không thể nạp checkpoint E4; hãy kiểm tra tệp và SHA-256 đã khóa.") from exc
        try:
            with (self.root / "configs/data.yaml").open(encoding="utf-8") as stream:
                data_config = yaml.safe_load(stream)
            self.transform = build_transforms(data_config, "inference")
            evaluation = data_config["preprocessing"]["evaluation"]
            self.resize = evaluation["resize"]
            self.crop = evaluation["center_crop"]
            self.preview_transform = transforms.Compose(self.transform.transforms[:-2])
        except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
            raise DemoError("Không thể đọc cấu hình tiền xử lý dùng chung.") from exc
        self.lock = threading.Lock()

    def preview(self, image: Image.Image, mode: str = STANDARD_MODE) -> Image.Image:
        """Return the model's RGB input just before tensor conversion and normalization."""
        prepared = prepare_image(image, mode, resize=self.resize, crop=self.crop)
        # Show the actual RGB pixels without display-time orientation or color profiles.
        return Image.fromarray(np.asarray(self.preview_transform(prepared)))

    def predict(self, path: str | Path | None, mode: str = STANDARD_MODE) -> dict:
        image, digest = read_image(path)
        return self.predict_image(image, digest, mode)

    def predict_image(self, image: Image.Image, digest: str, mode: str = STANDARD_MODE) -> dict:
        """Predict from a validated image, omitting classification fields on OOD rejection."""
        prepared = prepare_image(image, mode, resize=self.resize, crop=self.crop)
        tensor = self.transform(prepared).unsqueeze(0).to(self.device)
        try:
            with self.lock, torch.inference_mode():
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                logits = self.model(tensor)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                latency_ms = (time.perf_counter() - start) * 1000
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (1, 30):
                raise ValueError("E4 output must have shape [1,30]")
            raw = logits.detach().cpu().numpy()
            ood = self.ood_detector.predict(raw)
            energy, is_ood = float(ood["energy"][0]), bool(ood["is_ood"][0])
            result = calibrated_predictions(raw, self.temperature)
            confidence = float(result["confidences"][0])
            e7_accepted = bool(accept_mask([confidence], self.threshold)[0])
            accepted = (not is_ood) and e7_accepted
            prediction = {
                "accepted": accepted, "latency_ms": latency_ms, "image_digest": digest, "mode": mode,
                "ood": {"energy": energy, "threshold": self.ood_detector.threshold,
                        "temperature": self.ood_detector.temperature, "is_ood": is_ood},
            }
            if is_ood:
                return {**prediction, "status": STATUS_OOD_REJECT}

            status = STATUS_ACCEPT if e7_accepted else STATUS_E7_REJECT
            probabilities = result["probabilities"][0]
            top1 = int(result["predictions"][0])
            indices = np.argsort(-probabilities, kind="stable")[:5]
            return {**prediction, "status": status,
                    "class_id": top1, "name": self.names[top1], "confidence": confidence,
                    "top5": {self.names[int(i)]: float(probabilities[i]) for i in indices}}
        except DemoError:
            raise
        except Exception as exc:
            raise DemoError("Không thể dự đoán ảnh này. Vui lòng thử lại.") from exc

    def explain(self, path: str | Path | None, prediction: dict | None,
                mode: str = STANDARD_MODE) -> Image.Image:
        self._validate_explanation(prediction, mode)
        image, digest = read_image(path)
        return self._explain_validated(image, digest, prediction, mode)

    def explain_image(self, image: Image.Image, digest: str, prediction: dict | None,
                      mode: str = STANDARD_MODE) -> Image.Image:
        """Explain the server's validated RGB buffer without reopening an upload."""
        self._validate_explanation(prediction, mode)
        return self._explain_validated(image, digest, prediction, mode)

    @staticmethod
    def _validate_explanation(prediction: dict | None, mode: str) -> None:
        _validate_mode(mode)
        if not prediction:
            raise DemoError("Hãy dự đoán ảnh trước khi xem Grad-CAM.")
        if prediction.get("status") == STATUS_OOD_REJECT:
            raise DemoError("Ảnh có thể nằm ngoài phạm vi 30 giống chó được hỗ trợ nên không có Grad-CAM.")
        if mode != prediction.get("mode", STANDARD_MODE):
            raise DemoError("Chế độ xử lý đã thay đổi. Hãy dự đoán lại trước khi xem Grad-CAM.")

    def _explain_validated(self, image: Image.Image, digest: str, prediction: dict,
                           mode: str) -> Image.Image:
        if digest != prediction.get("image_digest"):
            raise DemoError("Ảnh đã thay đổi. Hãy dự đoán lại trước khi xem Grad-CAM.")
        try:
            prepared = prepare_image(image, mode, resize=self.resize, crop=self.crop)
            tensor = self.transform(prepared).unsqueeze(0).to(self.device)
            with self.lock:
                heatmap = generate_gradcam(self.model, tensor, target_class=int(prediction["class_id"]))
            pixels = np.asarray(self.preview_transform(prepared), dtype=np.float32) / 255.0
            from matplotlib import colormaps
            colors = colormaps["jet"](heatmap)[..., :3]
            overlay = np.clip(0.55 * pixels + 0.45 * colors, 0, 1)
            return Image.fromarray((overlay * 255).astype(np.uint8))
        except Exception as exc:
            raise DemoError("Không thể tạo Grad-CAM cho ảnh này. Vui lòng thử lại.") from exc

"""Launch the local DogBreedID V2 development application."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy DogBreedID V2 trên máy cá nhân.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint E4 đã được phê duyệt.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--qwen-model-dir", type=Path, help="Thư mục snapshot Qwen đã được xác minh.")
    parser.add_argument("--disable-comparison", action="store_true", help="Tắt nhánh SigLIP 2.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import uvicorn

    from app.gradio_v2 import build_app
    from app.inference_service import DemoError, InferenceService
    from app.vlm_runtime import create_native_runtime

    try:
        cnn = InferenceService(ROOT, checkpoint=args.checkpoint, device=args.device)
    except DemoError as exc:
        parser.exit(1, f"Không thể khởi động CNN: {exc}\n")
    runtime = create_native_runtime(
        cnn, enable_comparison=not args.disable_comparison, qwen_model_dir=args.qwen_model_dir,
    )
    with TemporaryDirectory(prefix="dogbreedid-v2-uploads-") as upload_root:
        os.environ["GRADIO_TEMP_DIR"] = upload_root
        uvicorn.run(
            build_app(runtime), host="127.0.0.1", port=args.port, access_log=False, timeout_graceful_shutdown=10,
        )


if __name__ == "__main__":
    main()

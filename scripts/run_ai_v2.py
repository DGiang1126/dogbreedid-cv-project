"""Internal AI process. Start via the DogBreedID V2 supervisor."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.product_worker import ProductServer, ProductWorker
from runtime_tools.dual_process import LifecycleError, read_bootstrap, watch_supervisor, write_endpoint


def serve(runtime, token: str, ready_file: Path) -> None:
    worker = ProductWorker(runtime)
    with ProductServer(worker, token) as server:
        worker.start()
        try:
            write_endpoint(ready_file, server.server_address[1])
            watch_supervisor(server.shutdown)
            server.serve_forever(poll_interval=0.1)
        finally:
            worker.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="DogBreedID V2 AI worker (internal).")
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--qwen-model-dir", type=Path)
    parser.add_argument("--disable-comparison", action="store_true")
    args = parser.parse_args()

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    from app.inference_service import DemoError, InferenceService
    from app.vlm_runtime import create_native_runtime

    try:
        boot = read_bootstrap()
        cnn = InferenceService(ROOT, checkpoint=args.checkpoint, device=args.device)
        runtime = create_native_runtime(
            cnn, enable_comparison=not args.disable_comparison, qwen_model_dir=args.qwen_model_dir,
        )
        serve(runtime, boot["token"], args.ready_file)
    except (DemoError, LifecycleError) as exc:
        parser.exit(1, f"AI startup failed: {exc}\n")


if __name__ == "__main__":
    main()

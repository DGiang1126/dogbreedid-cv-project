"""Launch and supervise DogBreedID V2 in separate native and UI environments."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_tools.dual_process import LifecycleError, launch_pair


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy DogBreedID V2 với hai môi trường Python.")
    parser.add_argument("--native-python", type=Path, required=True, help="Python của môi trường native.")
    parser.add_argument("--ui-python", type=Path, default=Path(sys.executable), help="Python của môi trường Gradio.")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint E4 đã được phê duyệt.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--qwen-model-dir", type=Path, help="Thư mục snapshot Qwen đã được xác minh.")
    parser.add_argument("--disable-comparison", action="store_true", help="Tắt nhánh SigLIP 2.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    native, ui = args.native_python.absolute(), args.ui_python.absolute()
    if native == ui or not native.is_file() or not ui.is_file():
        parser.error("Cần hai Python interpreter riêng và đường dẫn hợp lệ.")
    if not 0 <= args.port < 65536:
        parser.error("Cổng UI không hợp lệ.")
    ai_command = [str(native), "-B", "-X", "utf8", str(ROOT / "scripts/run_ai_v2.py"), "--device", args.device]
    for flag, path in (("--checkpoint", args.checkpoint), ("--qwen-model-dir", args.qwen_model_dir)):
        if path is not None:
            ai_command.extend((flag, str(path.absolute())))
    if args.disable_comparison:
        ai_command.append("--disable-comparison")
    ui_command = [str(ui), "-B", "-X", "utf8", str(ROOT / "scripts/run_ui_v2.py"), "--port", str(args.port)]

    print("Đang khởi động AI và giao diện cục bộ…", flush=True)
    try:
        with launch_pair(ai_command, ui_command) as pair:
            print(f"DogBreedID V2 · http://127.0.0.1:{pair.ui_port}/ · Ctrl+C để dừng.", flush=True)
            reported = False
            while pair.ui.poll() is None:
                if pair.ai.poll() is not None and not reported:
                    print("Tiến trình AI đã dừng. Giao diện sẽ báo dịch vụ AI chưa khả dụng.", flush=True)
                    reported = True
                sleep(0.2)
            if pair.ui.returncode:
                raise LifecycleError(f"UI stopped (exit {pair.ui.returncode}).")
    except KeyboardInterrupt:
        print("Đã dừng các tiến trình DogBreedID V2.", flush=True)
    except (LifecycleError, OSError) as exc:
        parser.exit(1, f"Không thể chạy DogBreedID V2: {exc}\n")


if __name__ == "__main__":
    main()

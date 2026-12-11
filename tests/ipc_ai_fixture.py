"""Synthetic AI subprocess for the dual-environment HTTP tests."""
import argparse
from pathlib import Path
import sys
from threading import Event
from time import monotonic
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import ImageOps
from pytest import MonkeyPatch

from app.vlm_runtime import create_native_runtime
from runtime_tools.dual_process import read_bootstrap
from scripts.run_ai_v2 import serve
from vlm_foundation.test_vlm_runtime import FixtureCNN, mock_drivers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    boot = read_bootstrap()
    controls = args.controls
    pause = controls / "hold-cnn"

    class SlowCNN(FixtureCNN):
        def predict(self, image, digest, mode):
            if pause.is_file():
                (controls / "cnn-entered").touch()
                deadline = monotonic() + 10
                while pause.is_file() and monotonic() < deadline:
                    Event().wait(0.02)
            return super().predict(image, digest, mode)

    cnn = SlowCNN()
    cnn.preview = Mock(side_effect=lambda image, mode:
                       ImageOps.pad(image, (224, 224)) if mode == "fit" else ImageOps.fit(image, (224, 224)))
    original_open = Path.open

    def tripwire(path, *a, **kw):
        if "synthetic-protected" in path.parts:
            (controls / "forbidden-read").touch()
            raise AssertionError("fixture path must not be read by AI")
        return original_open(path, *a, **kw)

    with MonkeyPatch.context() as mp:
        mock_drivers(mp)
        mp.setattr(Path, "open", tripwire)
        runtime = create_native_runtime(cnn, qwen_model_dir=controls / "mock-snapshot")
        classify = runtime._adapters.classify
        hold_vlm = controls / "hold-vlm"

        def delayed_comparison(*args, **kwargs):
            if hold_vlm.is_file():
                (controls / "vlm-entered").touch()
                deadline = monotonic() + 10
                while hold_vlm.is_file() and monotonic() < deadline:
                    Event().wait(0.02)
            return classify(*args, **kwargs)

        mp.setattr(runtime._adapters, "classify", delayed_comparison)
        serve(runtime, boot["token"], args.ready_file)


if __name__ == "__main__":
    main()

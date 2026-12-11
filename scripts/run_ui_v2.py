"""Internal Gradio process. It requires the UI environment only."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.product_ipc import ADDRESS, RuntimeClient
from runtime_tools.dual_process import LifecycleError, read_bootstrap, watch_supervisor, write_endpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="DogBreedID V2 Gradio worker (internal).")
    parser.add_argument("--ready-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    try:
        boot = read_bootstrap(ui=True)
    except LifecycleError as exc:
        parser.exit(1, f"UI startup failed: {exc}\n")

    import uvicorn
    from app.gradio_v2 import build_app

    runtime = RuntimeClient(boot["ai_port"], boot["token"])
    with TemporaryDirectory(prefix="dogbreedid-v2-uploads-") as uploads, socket.socket() as listener:
        os.environ["GRADIO_TEMP_DIR"] = uploads
        listener.bind((ADDRESS, args.port))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            build_app(runtime), host=ADDRESS, port=port, access_log=False, timeout_graceful_shutdown=10,
        ))
        write_endpoint(args.ready_file, port)
        watch_supervisor(lambda: setattr(server, "should_exit", True))
        server.run(sockets=[listener])


if __name__ == "__main__":
    main()

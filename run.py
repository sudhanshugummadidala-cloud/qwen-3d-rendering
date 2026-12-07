#!/usr/bin/env python3
"""Single-Command Master Runner for the 3D Digital Twin Engine.

    python run.py --input ./projects/sample_apartment/photos --launch

Flow: ingest photos -> align -> train 3DGS -> export .spz -> serve viewer on
http://localhost:3000 -> open default browser. Zero manual configuration.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))


def _bootstrap_hint() -> None:
    missing = []
    try:
        import cv2  # noqa: F401
        import fastapi  # noqa: F401
        import numpy  # noqa: F401
        import rich  # noqa: F401
    except Exception:  # noqa: BLE001
        missing.append("python deps")
    if missing and os.environ.get("TWINENGINE_NO_BOOTSTRAP") != "1":
        print("[run] Dependencies missing - bootstrapping environment once...")
        rc = subprocess.call([sys.executable, str(REPO_ROOT / "scripts" / "setup_env.py")])
        if rc != 0:
            print("[run] setup_env.py reported issues; attempting to continue anyway.")


def build_viewer_if_needed() -> bool:
    """`npm install && npm run build` inside viewer/ when dist/ is absent."""
    viewer = REPO_ROOT / "viewer"
    dist = viewer / "dist" / "index.html"
    if dist.exists():
        return True
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        print("[run] npm not found - serving API-only placeholder at / (viewer unbuilt).")
        return False
    print("[run] Building Three.js viewer bundle (one-time)...")
    if not (viewer / "node_modules").exists():
        subprocess.call([npm, "install", "--no-audit", "--no-fund"], cwd=str(viewer))
    subprocess.call([npm, "run", "build"], cwd=str(viewer))
    return dist.exists()


def serve(host: str, port: int) -> None:
    import uvicorn

    from engine.modules.server import create_app

    app = create_app()
    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    server.run()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local Pro Real Estate 3D Digital Twin Engine")
    ap.add_argument("--input", "-i", required=True, help="Folder of photos and/or MP4/MOV walkthroughs")
    ap.add_argument("--name", help="Project/scene name (defaults to input folder name)")
    ap.add_argument("--launch", action="store_true", help="Start web server + open browser")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--config", type=Path, default=None, help="Alternate pipeline.json")
    ap.add_argument("--setup-only", action="store_true", help="Provision env & weights, then exit")
    args = ap.parse_args(argv)

    if args.setup_only:
        return subprocess.call([sys.executable, str(REPO_ROOT / "scripts" / "setup_env.py")])

    _bootstrap_hint()

    from config.settings import load_config
    from engine.pipeline import run_pipeline

    cfg = load_config(args.config)
    host = args.host or cfg.host
    port = args.port or cfg.port

    t0 = time.time()
    result = run_pipeline(Path(args.input), project_name=args.name, cfg=cfg)
    if not result.ok:
        return 3

    print("\n──────────────── PIPELINE SUMMARY ────────────────")
    for k, v in result.summary_dict().items():
        print(f" {k:24s}: {v}")
    print(f" {'total_time_s':24s}: {time.time() - t0:.1f}")
    print(f" {'scene_dir':24s}: {result.scene_dir}")
    print("──────────────────────────────────────────────────\n")

    if not args.launch:
        print("[run] Reconstruct done. Add --launch to start the walkthrough server.")
        return 0

    build_viewer_if_needed()

    url = f"http://localhost:{port}"
    if cfg.auto_open_browser and not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"[run] Walkthrough ready → {url}   (Ctrl+C to stop)")
    try:
        serve(host, port)
    except KeyboardInterrupt:
        print("\n[run] server stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

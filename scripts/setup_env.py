#!/usr/bin/env python3
"""Environment Provisioning & Weight Downloader.

Usage (from repo root, any Python >= 3.9):

    python scripts/setup_env.py [--cuda cu121|cu124|cpu] [--skip-uv]

What it does
------------
1. Creates a dedicated Python 3.10 virtual environment with ``uv``.
2. Installs PyTorch (CUDA 12.1/12.4 wheels), torchvision, lightglue,
   opencv-python, fastapi, uvicorn, pydantic, rich and pipeline helpers.
3. Downloads missing helper weights into ``models/`` with MD5 integrity
   verification (SAM 2, LaMa, Real-ESRGAN x4+).

Idempotent: safe to re-run; everything already present is skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
VENV_DIR = REPO_ROOT / ".venv"

# Keep in sync with config/settings.py HELPER_WEIGHTS (duplicated here so this
# script runs on a bare interpreter with zero project imports).
WEIGHTS = [
    {
        "name": "Meta SAM 2 (hiera base+)",
        "target": MODELS_DIR / "sam2" / "sam2_hiera_base_plus.pt",
        "urls": [
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        ],
        "md5": "6ce3a19e98f4c14d364ba52321c7452b",
    },
    {
        "name": "LaMa Inpainting (big-lama)",
        "target": MODELS_DIR / "lama" / "big-lama.pt",
        "urls": [
            "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
        ],
        "md5": "0eaca3ebc651f1b0c87a7e88e428f9fb",
    },
    {
        "name": "Real-ESRGAN x4plus",
        "target": MODELS_DIR / "realesrgan" / "RealESRGAN_x4plus.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        ],
        "md5": "4fa0d28c2b93b47b8df412eb98b6c20b",
    },
]

BASE_PACKAGES = [
    "opencv-python",
    "fastapi",
    "uvicorn[standard]",
    "pydantic>=2",
    "rich",
    "typer",
    "pillow",
    "numpy<2",
    "scipy",
    "tqdm",
    "requests",
    "pycolmap>=0.6",
    "h5py",
]

CORE_PACKAGES = BASE_PACKAGES + ["torch", "torchvision", "lightglue"]


def log(msg: str) -> None:
    print(f"[setup] {msg}", flush=True)


def run(cmd: list[str], **kw) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    try:
        return subprocess.call([str(c) for c in cmd], **kw)
    except FileNotFoundError:
        log(f"ERROR: command not found: {cmd[0]}")
        return 127


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            data = fh.read(chunk)
            if not data:
                break
            h.update(data)
    return h.hexdigest()


def have_uv() -> bool:
    return shutil.which("uv") is not None


def create_venv(cuda_tag: str) -> bool:
    """Create .venv with Python 3.10 via uv (fallback: stdlib venv)."""
    if VENV_DIR.exists() and venv_python().exists():
        log(f"Virtual env already present at {VENV_DIR} - reusing.")
        return True
    if have_uv():
        rc = run(["uv", "venv", "--python", "3.10", str(VENV_DIR)])
        if rc == 0:
            return True
        log("uv venv failed; falling back to system python3 venv")
    exe = sys.executable
    return run([exe, "-m", "venv", str(VENV_DIR)]) == 0


def venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def pip_install(pkgs: list[str], index_url: str | None = None) -> bool:
    """Install packages into the .venv, preferring uv's installer."""
    py = venv_python()
    if have_uv():
        cmd = ["uv", "pip", "install", "--python", str(py)]
        if index_url:
            cmd += ["--default-index", index_url]
    else:
        cmd = [str(py), "-m", "pip", "install"]
        if index_url:
            cmd += ["--index-url", index_url]
    cmd += pkgs
    return run(cmd) == 0


def install_packages(cuda_tag: str) -> bool:
    index = {
        "cu121": "https://download.pytorch.org/whl/cu121",
        "cu124": "https://download.pytorch.org/whl/cu124",
        "cpu": "https://download.pytorch.org/whl/cpu",
    }[cuda_tag]
    torch_pkgs = ["torch", "torchvision"]
    ok = pip_install(torch_pkgs, index_url=index)
    if not ok and cuda_tag != "cpu":
        log(f"CUDA wheel install ({cuda_tag}) failed - retrying with default index")
        ok = pip_install(torch_pkgs)
    if not ok:
        return False
    return pip_install([p for p in CORE_PACKAGES if p not in torch_pkgs])


def download_weights(skip: bool) -> bool:
    if skip:
        return True
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for spec in WEIGHTS:
        target: Path = spec["target"]
        if target.exists():
            actual = md5_of(target)
            if actual == spec["md5"]:
                log(f"OK       {spec['name']} ({target.name}, md5 verified)")
                continue
            log(f"CORRUPT  {spec['name']} - md5 mismatch, re-downloading")
            target.unlink(missing_ok=True)
        ok = False
        for url in spec["urls"]:
            log(f"FETCH    {spec['name']} <- {url}")
            tmp = Path(tempfile.gettempdir()) / (target.name + ".part")
            try:
                _urlopen_download(url, tmp)
            except Exception as exc:  # noqa: BLE001
                log(f"  failed: {exc}")
                continue
            digest = md5_of(tmp)
            if digest != spec["md5"]:
                log(f"  md5 mismatch (got {digest}) - rejecting file")
                tmp.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), str(target))
            log(f"  saved  {target}")
            ok = True
            break
        all_ok = all_ok or ok
        if not ok:
            log(f"WARN     could not fetch {spec['name']}; pipeline will degrade gracefully")
    return all_ok


def _urlopen_download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "twinengine-setup/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        t0 = time.time()
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = 100.0 * done / total
                print(f"\r         ... {pct:5.1f}% of {total/1e6:.0f} MB", end="", flush=True)
        print()
    if dest.stat().st_size == 0:
        raise RuntimeError("empty download")


def verify_install() -> bool:
    py = venv_python()
    code = (
        "import sys;"
        "print('python', sys.version.split()[0]);"
        "\ntry:\n import torch\n print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())\n"
        "except Exception as e:\n print('torch MISSING:', e)\n"
        "\nfor m in ['cv2','fastapi','uvicorn','pydantic','rich']:\n"
        " try:\n  __import__(m); print(m,'ok')\n except Exception as e:\n  print(m,'MISSING',e)\n"
    )
    return run([py, "-c", code]) == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Provision the 3D Digital Twin environment")
    ap.add_argument("--cuda", choices=["cu121", "cu124", "cpu"], default=None,
                    help="PyTorch wheel flavor (auto-detect default: cu124)")
    ap.add_argument("--skip-packages", action="store_true", help="Only download weights")
    ap.add_argument("--skip-weights", action="store_true", help="Only install packages")
    args = ap.parse_args(argv)

    cuda_tag = args.cuda or os.environ.get("TWINENGINE_CUDA", "cu124")
    log(f"Repo root : {REPO_ROOT}")
    log(f"CUDA tag  : {cuda_tag}   (RTX 5050 8GB - driver 617.42 supports cu121/cu124)")

    if not args.skip_packages:
        if not create_venv(cuda_tag):
            log("ERROR: could not create virtual environment")
            return 1
        if not install_packages(cuda_tag):
            log("ERROR: package installation failed")
            return 2

    download_weights(skip=args.skip_weights)

    if not args.skip_packages:
        verify_install()

    log("Done. Activate with:")
    if os.name == "nt":
        log(r"  .venv\Scripts\activate    (or just use: python run.py --input <folder> --launch)")
    else:
        log("  source .venv/bin/activate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Central configuration for the Local Pro Real Estate 3D Digital Twin Engine.

All knobs (VRAM budget, model URLs, MD5 sums, pipeline defaults) live here so
the rest of the code base never hard-codes paths or hashes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

# ---------------------------------------------------------------------------
# Project layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("TWINENGINE_ROOT", Path(__file__).resolve().parents[1]))
MODELS_DIR = PROJECT_ROOT / "models"
PROJECTS_DIR = PROJECT_ROOT / "projects"
OUTPUT_DIR = PROJECT_ROOT / "output"
VIEWER_DIR = PROJECT_ROOT / "viewer"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}


# ---------------------------------------------------------------------------
# VRAM budget (RTX 5050 Laptop, 8 GB)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VramBudget:
    total_vram_gb: float = 8.0
    max_alloc_gb: float = 7.5          # hard ceiling -> prevents OOM crashes
    train_batch_shards: int = 2        # split large images to stay under budget
    tile_size_px: int = 2048           # rasterization tile size
    reduce_quality_on_oom: bool = True


VRAM = VramBudget()


# ---------------------------------------------------------------------------
# Helper weights downloaded by scripts/setup_env.py
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WeightSpec:
    name: str
    filename: str
    subdir: str
    urls: List[str]
    md5: str
    size_mb_approx: float


HELPER_WEIGHTS: List[WeightSpec] = [
    WeightSpec(
        name="Meta SAM 2 (hiera base+) - segmentation masks",
        filename="sam2_hiera_base_plus.pt",
        subdir="sam2",
        urls=[
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        ],
        md5="6ce3a19e98f4c14d364ba52321c7452b",
        size_mb_approx=320.0,
    ),
    WeightSpec(
        name="LaMa Inpainting (big-lama) - remove tripods/reflections",
        filename="big-lama.pt",
        subdir="lama",
        urls=[
            "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
        ],
        md5="0eaca3ebc651f1b0c87a7e88e428f9fb",
        size_mb_approx=200.0,
    ),
    WeightSpec(
        name="Real-ESRGAN x4plus - upscale low-res phone photos",
        filename="RealESRGAN_x4plus.pth",
        subdir="realesrgan",
        urls=[
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        ],
        md5="4fa0d28c2b93b47b8df412eb98b6c20b",
        size_mb_approx=65.0,
    ),
]

# Pre-existing local weights (expected on the user's Windows machine).
LOCAL_WEIGHTS = {
    "Hunyuan3D-2.1": MODELS_DIR / "Hunyuan3D-2.1",
    "LGM": MODELS_DIR / "LGM",
    "TripoSR": MODELS_DIR / "TripoSR",
    "HunyuanWorld-1": MODELS_DIR / "HunyuanWorld-1",
}


# ---------------------------------------------------------------------------
# Pipeline defaults
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    # Ingest / keyframe extraction
    keyframe_step_meters: float = 0.5      # 1 frame every 0.5 m of camera motion
    blur_laplacian_threshold: float = 80.0 # below -> blurry, rejected
    min_image_dim: int = 640
    max_image_dim: int = 3072              # downscale beyond this (VRAM safety)
    upscale_if_below: int = 1280           # run Real-ESRGAN when smaller

    # Alignment
    matcher: str = "lightglue"             # superpoint + lightglue
    max_features: int = 4096
    ransac_thresh_px: float = 3.0
    expose_per_image_optimizer: bool = True  # per-camera exposure compensation

    # Training (3DGS + mip anti-aliasing)
    train_iterations: int = 7000
    sh_degree: int = 3
    mip_splatting: bool = True
    densify_until_iter: int = 5000
    save_ply_every: int = 3000
    seed: int = 42

    # Export
    export_spz: bool = True
    spz_target_mb_max: float = 30.0

    # Server
    host: str = "127.0.0.1"
    port: int = 3000
    auto_open_browser: bool = True

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

    @classmethod
    def from_json(cls, path: Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        cfg = cls()
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline.json"


def load_config(path: Path | None = None) -> PipelineConfig:
    p = path or DEFAULT_CONFIG_PATH
    if p.exists():
        try:
            return PipelineConfig.from_json(p)
        except Exception:  # noqa: BLE001 - config must never crash the CLI
            pass
    return PipelineConfig()


# Room presets used by the viewer UI overlay.
ROOM_PRESETS: List[Dict[str, Any]] = [
    {"id": "living", "name": "Living Room", "pos": [0.0, 1.6, 0.0], "yaw": 0.0},
    {"id": "kitchen", "name": "Kitchen", "pos": [4.2, 1.6, -1.0], "yaw": 1.57},
    {"id": "master", "name": "Master Bedroom", "pos": [-3.5, 1.6, 2.8], "yaw": -1.2},
    {"id": "balcony", "name": "Balcony", "pos": [0.5, 1.6, 6.0], "yaw": 3.14},
]

__all__ = [
    "PROJECT_ROOT",
    "MODELS_DIR",
    "PROJECTS_DIR",
    "OUTPUT_DIR",
    "VIEWER_DIR",
    "IMAGE_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "VRAM",
    "VramBudget",
    "HELPER_WEIGHTS",
    "LOCAL_WEIGHTS",
    "PipelineConfig",
    "load_config",
    "ROOM_PRESETS",
]

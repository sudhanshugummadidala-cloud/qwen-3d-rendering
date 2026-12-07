"""Stage 1 - Ingest & Quality Filtering.

* Walks an input folder for images and MP4/MOV walkthrough videos.
* Extracts keyframes from video at ~1 frame per ``keyframe_step_meters`` of
  apparent motion (estimated with optical-flow magnitude), rejecting blurry
  frames via Laplacian variance.
* Upscales low-resolution / heavily-compressed smartphone photos with
  Real-ESRGAN x4+ when the weight is available; otherwise falls back to a
  high-quality Lanczos upscale so the pipeline never blocks.
* Normalises EXIF orientation, caps max dimension (VRAM safety) and writes
  clean JPEGs into ``<project>/processed/``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

try:
    from config.settings import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, PipelineConfig
except ImportError:  # pragma: no cover - allows `python engine/modules/ingest.py`
    from settings import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, PipelineConfig  # type: ignore

ImageLike = np.ndarray  # BGR uint8


# ---------------------------------------------------------------------------
@dataclass
class FrameRecord:
    path: Path
    source: str                    # "photo" | "video:<name>"
    sharpness: float               # Laplacian variance
    width: int
    height: int
    upscaled: bool = False
    rejected_reason: Optional[str] = None


@dataclass
class IngestReport:
    accepted: List[FrameRecord] = field(default_factory=list)
    rejected: List[FrameRecord] = field(default_factory=list)
    videos_processed: int = 0
    keyframes_extracted: int = 0

    @property
    def n(self) -> int:
        return len(self.accepted)


# ---------------------------------------------------------------------------
def laplacian_sharpness(img: ImageLike) -> float:
    """Variance of the Laplacian - classic blur metric (higher = sharper)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_motion(prev_gray: np.ndarray, gray: np.ndarray) -> float:
    """Rough camera translation proxy via Farneback optical-flow magnitude."""
    if prev_gray is None:
        return math.inf
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag = np.linalg.norm(flow, axis=2)
    return float(np.median(mag))


def _normalize_exif(path: Path, img: ImageLike) -> ImageLike:
    try:
        from PIL import Image, ExifTags  # noqa: F401

        with Image.open(path) as pil:
            orient = pil.getexif().get(274, 1)
    except Exception:  # noqa: BLE001
        return img
    rots = {
        3: cv2.ROTATE_180,
        6: cv2.ROTATE_90_CLOCKWISE,
        8: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if orient in rots:
        img = cv2.rotate(img, rots[orient])
    elif orient in (2, 4, 5, 7):
        img = cv2.flip(img, 1)
    return img


def resize_max_dim(img: ImageLike, max_dim: int) -> ImageLike:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_dim or m == 0:
        return img
    s = max_dim / float(m)
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
class RealESRGNUpscaler:
    """Lazy Real-ESRGAN wrapper; degrades to Lanczos if torch/weights absent."""

    def __init__(self, weight_path: Path, tile: int = 256) -> None:
        self.weight_path = weight_path
        self.tile = tile
        self._model = None
        self._device = None

    def available(self) -> bool:
        return self.weight_path.exists()

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if not self.available():
            return False
        try:
            import torch  # local import: heavy

            from .realesrgan_arch import RRDBNet

            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                            num_block=23, num_grow_ch=32, scale=4)
            sd = torch.load(str(self.weight_path), map_location="cpu")
            params = sd.get("params_ema", sd.get("params", sd))
            params = {k[7:] if k.startswith("module.") else k: v
                      for k, v in params.items() if k != "__metadata__"}
            model.load_state_dict(params, strict=True)
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = model.eval().to(self._device)
            for p in self._model.parameters():
                p.requires_grad_(False)
            return True
        except Exception:  # noqa: BLE001 - any failure -> graceful fallback
            self._model = None
            return False

    def upscale(self, img: ImageLike) -> ImageLike:
        if not self._load():
            h, w = img.shape[:2]
            return cv2.resize(img, (w * 4, h * 4), interpolation=cv2.INTER_LANCZOS4)
        import torch

        t = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0
        out_tiles = []
        _, H, W = t.shape
        with torch.no_grad():
            for y in range(0, H, self.tile):
                row = []
                for x in range(0, W, self.tile):
                    tile = t[:, y:y + self.tile, x:x + self.tile][None]
                    e = self._model(tile)
                    row.append(e[0].cpu().numpy())
                out_tiles.append(np.concatenate(row, axis=2))
            out = np.concatenate(out_tiles, axis=1)
        out = (np.clip(out, 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
        return out[:, :, ::-1]


# ---------------------------------------------------------------------------
def iter_input_files(input_dir: Path) -> Tuple[List[Path], List[Path]]:
    photos, videos = [], []
    for p in sorted(input_dir.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            photos.append(p)
        elif ext in VIDEO_EXTENSIONS:
            videos.append(p)
    return photos, videos


def extract_keyframes(
    video_path: Path,
    out_dir: Path,
    cfg: PipelineConfig,
    fps_target_dist_m: Optional[float] = None,
) -> Iterable[Tuple[np.ndarray, float]]:
    """Yield (frame, motion_estimate) keeping ~1 frame per step of movement.

    Motion between consecutive frames is estimated by median optical-flow
    magnitude which correlates with parallax/translation; we accumulate it and
    emit a keyframe whenever the accumulated displacement crosses one step.
    """
    step_px = max(4.0, (fps_target_dist_m or cfg.keyframe_step_meters) * 40.0)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    prev_gray = None
    acc = math.inf  # force first frame
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2))
        acc += estimate_motion(prev_gray, gray)
        if acc >= step_px:
            sharp = laplacian_sharpness(frame)
            if sharp >= cfg.blur_laplacian_threshold:
                yield frame, acc
                acc = 0.0
            # blurry frames do NOT reset the accumulator
        prev_gray = gray
        idx += 1
    cap.release()


def ingest(
    input_dir: Path,
    output_dir: Path,
    cfg: PipelineConfig,
    realesrgan_weight: Optional[Path] = None,
) -> IngestReport:
    """Run the full Stage-1 ingestion; returns a report of kept/rejected frames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = IngestReport()
    upscaler = RealESRGNUpscaler(realesrgan_weight) if realesrgan_weight else None

    photos, videos = iter_input_files(Path(input_dir))

    def handle_image(img: ImageLike, source: str, origin: Path) -> None:
        rec_src = origin
        sharp = laplacian_sharpness(img)
        h, w = img.shape[:2]
        upscaled = False
        if min(h, w) < cfg.min_image_dim:
            rec = FrameRecord(rec_src, source, sharp, w, h, False, "too_small")
            report.rejected.append(rec)
            return
        if upscaler and max(h, w) < cfg.upscale_if_below and upscaler.available():
            img = upscaler.upscale(img)
            upscaled = True
            h, w = img.shape[:2]
        img = resize_max_dim(img, cfg.max_image_dim)
        h, w = img.shape[:2]
        rec = FrameRecord(rec_src, source, sharp, w, h, upscaled)
        if sharp < cfg.blur_laplacian_threshold:
            rec.rejected_reason = "blurry"
            report.rejected.append(rec)
            return
        out_path = output_dir / f"{origin.stem}_{len(report.accepted):05d}.jpg"
        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rec.path = out_path
        report.accepted.append(rec)

    for photo in photos:
        img = cv2.imread(str(photo), cv2.IMREAD_COLOR)
        if img is None:
            report.rejected.append(FrameRecord(photo, "photo", 0, 0, 0, False, "unreadable"))
            continue
        img = _normalize_exif(photo, img)
        handle_image(img, "photo", photo)

    for video in videos:
        report.videos_processed += 1
        for frame, motion in extract_keyframes(video, output_dir, cfg):
            synth = video.with_suffix("")  # naming only
            handle_image(frame, f"video:{video.name}", synth)
            report.keyframes_extracted += 1

    return report

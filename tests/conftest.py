"""Shared pytest fixtures: synthetic apartment photo set + temp paths."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _room_scene(rng: np.random.Generator, shift_px: int, exposure: float) -> np.ndarray:
    """Synthesise a 'room' with strong texture (checker walls, furniture boxes)."""
    w, h = 960, 640
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    # checkerboard back wall
    sq = 40
    for y in range(0, h // 2, sq):
        for x in range(0, w, sq):
            c = 200 if ((x // sq) + (y // sq)) % 2 else 70
            img[y:y + sq, x:x + sq] = (c, c - 15, c - 35)
    # floor perspective grid
    for i in range(30):
        yy = h // 2 + i * i // 2
        if yy >= h:
            break
        cv2.line(img, (0, yy), (w, yy), (60, 55, 50), 2)
        cv2.line(img, (i * 40 - shift_px, h // 2), (i * 80 - 2 * shift_px, h), (70, 65, 60), 1)
    # furniture blocks
    cv2.rectangle(img, (180 - shift_px // 2, 300), (420 - shift_px // 2, 520), (35, 90, 150), -1)
    cv2.rectangle(img, (560 - shift_px // 2, 260), (760 - shift_px // 2, 500), (150, 60, 40), -1)
    cv2.circle(img, (480 - shift_px, 120), 45, (250, 240, 200), -1)  # window glare blob
    img = (img.astype(np.float32) * exposure).clip(0, 255).astype(np.uint8)
    noise = rng.normal(0, 3, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


@pytest.fixture()
def photos_dir(tmp_path: Path) -> Path:
    """8 overlapping, unordered, differently-exposed room photos."""
    d = tmp_path / "photos"
    d.mkdir()
    rng = np.random.default_rng(7)
    exposures = [0.8, 1.25, 1.0, 0.7, 1.4, 0.95, 1.1, 0.85]
    order = [0, 3, 1, 6, 2, 5, 4, 7]  # deliberately shuffled capture order
    for name_i, scene_i in enumerate(order):
        img = _room_scene(rng, shift_px=scene_i * 55, exposure=exposures[scene_i])
        cv2.imwrite(str(d / f"IMG_{name_i:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return d


@pytest.fixture()
def blurry_and_small_dir(photos_dir: Path) -> Path:
    """Adds one heavily blurred and one tiny image to the good set."""
    rng = np.random.default_rng(1)
    base = _room_scene(rng, 20, 1.0)
    cv2.imwrite(str(photos_dir / "blurry_0001.jpg"),
                cv2.GaussianBlur(base, (31, 31), 12))
    cv2.imwrite(str(photos_dir / "tiny_0002.jpg"),
                cv2.resize(base, (320, 200)))
    return photos_dir


@pytest.fixture()
def video_file(tmp_path: Path) -> Path:
    """Short synthetic walkthrough MP4 (panning across the room scene)."""
    path = tmp_path / "walkthrough.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, 24.0, (640, 420))
    rng = np.random.default_rng(3)
    for i in range(90):
        frame = _room_scene(rng, shift_px=i * 12, exposure=1.0 + 0.002 * i)
        vw.write(cv2.resize(frame, (640, 420)))
    vw.release()
    return path


@pytest.fixture()
def out_root(tmp_path: Path) -> Path:
    p = tmp_path / "output"
    p.mkdir()
    return p

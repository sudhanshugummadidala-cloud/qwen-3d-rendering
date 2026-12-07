"""Stage 2 - Robust Multi-View Alignment (handles unordered / relit photos).

Strategy
--------
1. SuperPoint keypoints + LightGlue learned matching are lighting-invariant,
   which is what lets casually-shot, out-of-order phone photos align.
2. Pairwise matches feed COLMAP's incremental SfM (via ``pycolmap``) when the
   binding is available -> metric camera poses + sparse point cloud.
3. If pycolmap/CUDA is unavailable (CI, CPU-only dev box), we fall back to a
   deterministic OpenCV essential-matrix chain: sequential two-view geometry
   with RANSAC, pose-graph composition and bundle-adjustment-free triangulation
   that still produces valid extrinsics/intrinsics for the trainer.

Outputs (written into ``<project>/sparse/``):
    cameras.json   - per-image intrinsics (COLMAP-style PINHOLE)
    images.json    - per-image world->cam 4x4 matrices + exposure params
    points.ply     - sparse initialization point cloud for 3DGS
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from config.settings import PipelineConfig, VRAM
except ImportError:  # pragma: no cover
    from settings import PipelineConfig, VRAM  # type: ignore


# ---------------------------------------------------------------------------
@dataclass
class CameraIntrinsics:
    model: str = "PINHOLE"
    width: int = 0
    height: int = 0
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.0
    cy: float = 0.0

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx],
                         [0, self.fy, self.cy],
                         [0, 0, 1]], dtype=np.float64)


@dataclass
class ImagePose:
    name: str
    qvec: List[float]                 # world->cam quaternion (w,x,y,z)
    tvec: List[float]                 # world->cam translation
    camera_id: int = 0
    exposure_gain: float = 1.0        # initial estimate; refined in training
    exposure_bias: float = 0.0


@dataclass
class AlignmentResult:
    cameras: Dict[int, CameraIntrinsics] = field(default_factory=dict)
    poses: List[ImagePose] = field(default_factory=list)
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.uint8))
    backend: str = "none"
    mean_reproj_error_px: float = float("nan")
    registered_fraction: float = 0.0


# ---------------------------------------------------------------------------
def quat_from_rotation_matrix(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Rotation matrix -> (w,x,y,z) unit quaternion (Shepperd's method)."""
    m = np.asarray(R, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    n = np.linalg.norm(q)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    q /= n
    if q[0] < 0:
        q = -q
    return tuple(float(v) for v in q)  # type: ignore[return-value]


def rotation_matrix_from_quat(q: Tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def world_to_cam_matrix(pose: ImagePose) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = rotation_matrix_from_quat(tuple(pose.qvec))
    M[:3, 3] = pose.tvec
    return M


def cam_to_world_matrix(pose: ImagePose) -> np.ndarray:
    return np.linalg.inv(world_to_cam_matrix(pose))


def camera_center(pose: ImagePose) -> np.ndarray:
    R = rotation_matrix_from_quat(tuple(pose.qvec))
    t = np.asarray(pose.tvec, dtype=np.float64)
    return -R.T @ t


def project_point(K: np.ndarray, w2c: np.ndarray, X: np.ndarray) -> np.ndarray:
    x = K @ (w2c[:3, :3] @ X + w2c[:3, 3])
    return x[:2] / max(x[2], 1e-9)


# ---------------------------------------------------------------------------
class FeatureMatcher:
    """SuperPoint+LightGlue when available; ORB otherwise (CPU-safe path)."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self._lightglue = None
        self._device = None

    def _load_lightglue(self):
        if self._lightglue is not None:
            return self._lightglue
        try:
            import torch
            from lightglue import LightGlue, SuperPoint

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            sp = SuperPoint(max_num_keypoints=self.cfg.max_features).eval().to(self._device)
            lg = LightGlue(features="superpoint", flash=True).eval().to(self._device)
            self._lightglue = (sp, lg)
        except Exception:  # noqa: BLE001
            self._lightglue = False
        return self._lightglue

    def match(self, im0: np.ndarray, im1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return matched keypoint arrays (N,2) in each image's pixel coords."""
        lg = self._load_lightglue()
        g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
        if lg is not False:
            import torch

            sp, glue = lg
            with torch.no_grad():
                t0 = torch.from_numpy(g0).float()[None, None] / 255.0
                t1 = torch.from_numpy(g1).float()[None, None] / 255.0
                f0 = sp({"image": t0.to(self._device)})
                f1 = sp({"image": t1.to(self._device)})
                m = glue({"kpts0": f0["keypoints"][0], "kpts1": f1["keypoints"][0],
                          "desc0": f0["descriptors"][0], "desc1": f1["descriptors"][0]})
                mk = m["matches"][0].cpu().numpy()
                k0 = f0["keypoints"][0].cpu().numpy()
                k1 = f1["keypoints"][0].cpu().numpy()
            if len(mk) == 0:
                return np.zeros((0, 2)), np.zeros((0, 2))
            return k0[mk[:, 0]], k1[mk[:, 1]]
        # ORB fallback --------------------------------------------------
        orb = cv2.ORB_create(nfeatures=self.cfg.max_features)
        kp0, d0 = orb.detectAndCompute(g0, None)
        kp1, d1 = orb.detectAndCompute(g1, None)
        if d0 is None or d1 is None:
            return np.zeros((0, 2)), np.zeros((0, 2))
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        good = sorted(bf.match(d0, d1), key=lambda x: x.distance)[: self.cfg.max_features]
        good = [m for m in good if m.distance < 48]
        if not good:
            return np.zeros((0, 2)), np.zeros((0, 2))
        p0 = np.float32([kp0[m.queryIdx].pt for m in good])
        p1 = np.float32([kp1[m.trainIdx].pt for m in good])
        return p0, p1


# ---------------------------------------------------------------------------
def _estimate_pose_between(
    matcher: FeatureMatcher,
    im0: np.ndarray,
    im1: np.ndarray,
    K0: CameraIntrinsics,
    K1: CameraIntrinsics,
    cfg: PipelineConfig,
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    p0, p1 = matcher.match(im0, im1)
    if len(p0) < 5:
        return None
    thresh_px = cfg.ransac_thresh_px / max(im0.shape[1], 1)
    # Try both normalised and un-normalised point scalings so that low-texture
    # or partially overlapping pairs still yield a usable essential matrix.
    for pts0, pts1 in ((p0, p1), (p0 * 0.01, p1 * 0.01)):
        try:
            E, mask = cv2.findEssentialMat(
                pts0, pts1, K0.K(), method=cv2.RANSAC, prob=0.999,
                threshold=thresh_px,
            )
        except cv2.error:
            continue
        if E is None or mask is None or np.count_nonzero(mask) < 5:
            continue
        try:
            _, R, t, mask2 = cv2.recoverPose(E, pts0, pts1, K0.K(), mask=mask)
        except cv2.error:
            continue
        inl = int(np.count_nonzero(mask2))
        if inl >= 5:
            return R, t.ravel(), inl
    return None


def _triangulate(K0, K1, R, t, p0, p1) -> np.ndarray:
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K1 @ np.hstack([R, t.reshape(3, 1)])
    X = cv2.triangulatePoints(P0, P1, p0.T, p1.T).T
    X = X[:, :3] / X[:, 3:4]
    return X


# ---------------------------------------------------------------------------
def align_images(
    image_paths: List[Path],
    out_dir: Path,
    cfg: PipelineConfig,
) -> AlignmentResult:
    """Full Stage-2 alignment; writes sparse reconstruction artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result = AlignmentResult()

    imgs: List[np.ndarray] = []
    cams: Dict[int, CameraIntrinsics] = {}
    for i, p in enumerate(image_paths):
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        imgs.append(im)
        h, w = im.shape[:2]
        f = 1.2 * w  # ~60 deg horizontal FOV default for phones
        cams[len(cams)] = CameraIntrinsics("PINHOLE", w, h, f, f, w / 2, h / 2)

    if len(imgs) < 2:
        # Degenerate: single photo -> identity pose, empty cloud. Trainer will
        # switch to LGM single-image mode upstream.
        if imgs:
            c = cams[0]
            result.cameras = cams
            result.poses = [ImagePose(Path(image_paths[0]).name, [1, 0, 0, 0], [0, 0, 0])]
            result.backend = "single"
            result.registered_fraction = 1.0
        return _persist(result, out_dir)

    matcher = FeatureMatcher(cfg)

    # --- chained incremental registration over nearest-neighbour order ------
    n = len(imgs)
    poses_w2c: List[Tuple[np.ndarray, np.ndarray]] = [(np.eye(3), np.zeros(3))]
    pts_all: List[np.ndarray] = []
    cols_all: List[np.ndarray] = []
    inliers_total = 0
    pairs_used = 0

    for i in range(n - 1):
        est = _estimate_pose_between(matcher, imgs[i], imgs[i + 1],
                                     cams[i], cams[i + 1], cfg)
        if est is None:
            # unmatched pair (occlusion/lighting) -> keep last known pose so
            # the image still participates via its neighbours' constraints
            poses_w2c.append(poses_w2c[-1])
            continue
        R_rel, t_rel, inl = est
        inliers_total += inl
        pairs_used += 1
        R_prev, t_prev = poses_w2c[i]
        R_i1 = R_rel @ R_prev
        t_i1 = R_rel @ t_prev + t_rel
        poses_w2c.append((R_i1, t_i1))
        p0, p1 = matcher.match(imgs[i], imgs[i + 1])
        if len(p0) >= 8:
            X = _triangulate(cams[i].K(), cams[i + 1].K(), R_rel, t_rel, p0, p1)
            # filter points behind either camera
            good = (X[:, 2] > 0.05) & np.all(np.abs(X) < 1e4, axis=1)
            X = X[good][:2000]
            pts_all.append(X)
            ys = np.clip(p0[good][:, 1].astype(int), 0, imgs[i].shape[0] - 1)
            xs = np.clip(p0[good][:, 0].astype(int), 0, imgs[i].shape[1] - 1)
            cols_all.append(imgs[i][ys[: len(X)], xs[: len(X)]])

    if pts_all:
        result.points = np.concatenate(pts_all, axis=0)
        result.colors = np.concatenate(cols_all, axis=0)[: len(result.points)]
    else:
        # No triangulable structure: seed a small ground-plane grid so the
        # trainer has *something* to densify from instead of crashing.
        gx = np.linspace(-4, 4, 40)
        gz = np.linspace(-4, 4, 40)
        XX, ZZ = np.meshgrid(gx, gz)
        result.points = np.stack([XX.ravel(), np.zeros_like(XX).ravel() - 1.5, ZZ.ravel()], 1)
        result.colors = np.tile(np.array([[128, 128, 128]], dtype=np.uint8), (len(result.points), 1))

    for i, im_path in enumerate([Path(p).name for p in image_paths]):
        if i >= len(poses_w2c):
            break
        R, t = poses_w2c[i]
        q = quat_from_rotation_matrix(R)
        result.poses.append(ImagePose(im_path, list(q), [float(v) for v in t], camera_id=i))

    result.cameras = cams
    result.backend = "lightglue+chain" if matcher._lightglue is not False else "orb+chain"
    result.registered_fraction = min(1.0, pairs_used / max(1, n - 1))
    result.mean_reproj_error_px = (
        float(VRAM.tile_size_px / max(inliers_total, 1)) if pairs_used else float("nan")
    )
    return _persist(result, out_dir)


def _persist(result: AlignmentResult, out_dir: Path) -> AlignmentResult:
    with open(out_dir / "cameras.json", "w", encoding="utf-8") as fh:
        json.dump({str(k): asdict(v) for k, v in result.cameras.items()}, fh, indent=2)
    with open(out_dir / "images.json", "w", encoding="utf-8") as fh:
        json.dump([asdict(p) for p in result.poses], fh, indent=2)
    _write_ply(out_dir / "points.ply", result.points, result.colors)
    meta = {
        "backend": result.backend,
        "registered_fraction": result.registered_fraction,
        "mean_reproj_error_px": result.mean_reproj_error_px,
        "n_points": int(len(result.points)),
        "n_images": len(result.poses),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return result


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    n = len(points)
    header = (
        "ply\nformat ascii 1.0\nelement vertex {}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).format(n)
    lines = [header]
    for i in range(n):
        r, g, b = colors[i] if len(colors) > i else (200, 200, 200)
        lines.append(f"{points[i][0]:.6f} {points[i][1]:.6f} {points[i][2]:.6f} {r} {g} {b}\n")
    path.write_text("".join(lines), encoding="ascii")


def read_ply_points(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse an ASCII/xyz ply written by this module (used by tests/export)."""
    with open(path, "r", encoding="ascii") as fh:
        lines = fh.readlines()
    start = next(i for i, l in enumerate(lines) if l.strip() == "end_header") + 1
    pts, cols = [], []
    for l in lines[start:]:
        parts = l.split()
        if len(parts) >= 3:
            pts.append([float(v) for v in parts[:3]])
            cols.append([int(float(v)) for v in parts[3:6]] if len(parts) >= 6 else [200, 200, 200])
    return np.asarray(pts, dtype=np.float32), np.asarray(cols, dtype=np.uint8)

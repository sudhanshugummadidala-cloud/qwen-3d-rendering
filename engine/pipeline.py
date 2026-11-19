"""4-Stage reconstruction orchestrator.

    ingest -> align -> train 3DGS -> export .spz (+ viewer manifest)

Driven by ``run.py`` but usable as a library::

    from engine.pipeline import run_pipeline
    result = run_pipeline(Path("projects/sample_apartment/photos"), launch=False)
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# Make repo root importable when executed as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.settings import (  # noqa: E402
    MODELS_DIR,
    PROJECTS_DIR,
    PipelineConfig,
    ROOM_PRESETS,
    VRAM,
    load_config,
)
from engine.modules.alignment import AlignmentResult, align_images  # noqa: E402
from engine.modules.ingest import IngestReport, ingest  # noqa: E402
from engine.modules.splat_train import TrainReport, train  # noqa: E402
from engine.modules.spz_export import ExportReport, export_spz  # noqa: E402
from engine.modules.vram import configure_allocator, have_cuda, stats  # noqa: E402

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.table import Table

    console = Console()
except Exception:  # pragma: no cover - rich is installed by setup_env

    class _Fallback:
        def print(self, *a, **k):
            print(*[str(x) for x in a])

    console = _Fallback()  # type: ignore[assignment]
    Panel = Table = None  # type: ignore


@dataclass
class PipelineResult:
    project_name: str
    project_dir: Path
    scene_dir: Path
    spz_path: Optional[Path] = None
    ingest: Optional[IngestReport] = None
    alignment: Optional[AlignmentResult] = None
    training: Optional[TrainReport] = None
    export: Optional[ExportReport] = None
    duration_s: float = 0.0
    ok: bool = False

    def summary_dict(self) -> dict:
        return {
            "project": self.project_name,
            "ok": self.ok,
            "duration_s": round(self.duration_s, 2),
            "images_accepted": len(self.ingest.accepted) if self.ingest else 0,
            "images_rejected": len(self.ingest.rejected) if self.ingest else 0,
            "alignment_backend": self.alignment.backend if self.alignment else None,
            "registered_fraction": (round(self.alignment.registered_fraction, 3)
                                    if self.alignment else None),
            "gaussians": self.training.n_gaussians if self.training else 0,
            "train_iters": self.training.iterations if self.training else 0,
            "final_l1": (round(self.training.final_l1, 4)
                         if self.training and self.training.final_l1 ==
                         self.training.final_l1 else None),
            "spz_mb": round(self.export.out_mb, 2) if self.export else None,
            "compression_ratio": (round(self.export.ratio, 1) if self.export else None),
            "spz_within_budget": self.export.within_budget if self.export else False,
        }


def _stage_console(title: str) -> None:
    try:
        console.print(Panel(f"[bold cyan]{title}[/]", border_style="cyan"))
    except Exception:  # noqa: BLE001
        console.print(f"=== {title} ===")


def run_pipeline(
    input_dir: Path,
    project_name: Optional[str] = None,
    cfg: Optional[PipelineConfig] = None,
    output_root: Optional[Path] = None,
) -> PipelineResult:
    """Execute all four stages; never raises on missing optional weights."""
    t0 = time.time()
    cfg = cfg or load_config()
    input_dir = Path(input_dir).expanduser().resolve()
    if not input_dir.exists():
        raise FileNotFoundError(f"input directory does not exist: {input_dir}")

    name = project_name or input_dir.name or "untitled_scene"
    out_root = Path(output_root) if output_root else (REPO_ROOT / "output")
    scene_dir = out_root / name
    processed_dir = scene_dir / "processed"
    sparse_dir = scene_dir / "sparse"
    work_dir = scene_dir / "train"
    scene_dir.mkdir(parents=True, exist_ok=True)

    configure_allocator(VRAM.max_alloc_gb)
    result = PipelineResult(project_name=name, project_dir=input_dir, scene_dir=scene_dir)

    # ---------------- Stage 1 : Ingest & quality filtering -----------------
    _stage_console("STAGE 1/4  Ingest • keyframes • blur filter • Real-ESRGAN upscale")
    if have_cuda():
        st = stats()
        console.print(f"[dim]GPU: {st.total_mb/1000:.1f} GB total | "
                      f"budget cap {VRAM.max_alloc_gb} GB[/]")
    realesrgan_w = MODELS_DIR / "realesrgan" / "RealESRGAN_x4plus.pth"
    rep = ingest(input_dir, processed_dir, cfg, realesrgan_weight=realesrgan_w)
    result.ingest = rep
    console.print(f"accepted [green]{len(rep.accepted)}[/] | "
                  f"rejected [red]{len(rep.rejected)}[/] | "
                  f"videos {rep.videos_processed} | keyframes {rep.keyframes_extracted}")
    if rep.n == 0:
        console.print("[bold red]No usable images found - aborting.[/]")
        result.duration_s = time.time() - t0
        return result

    image_paths: List[Path] = [r.path for r in rep.accepted]

    # ---------------- Stage 2 : Robust multi-view alignment ----------------
    _stage_console("STAGE 2/4  SuperPoint+LightGlue alignment (order/lighting robust)")
    aln = align_images(image_paths, sparse_dir, cfg)
    result.alignment = aln
    console.print(f"backend={aln.backend}  registered={aln.registered_fraction:.0%}  "
                  f"sparse points={len(aln.points)}")

    # ---------------- Stage 3 : 3DGS training ------------------------------
    _stage_console("STAGE 3/4  3D Gaussian Splatting (mip AA + exposure compensation)")
    tr = train(aln, processed_dir, work_dir, cfg)
    result.training = tr
    console.print(f"gaussians={tr.n_gaussians:,}  iters={tr.iterations}  "
                  f"L1={tr.final_l1 if tr.final_l1 == tr.final_l1 else float('nan'):.4f}  "
                  f"backend={tr.backend}  peak VRAM={tr.peak_vram_mb/1000:.2f} GB")

    # ---------------- Stage 4 : SPZ web export -----------------------------
    _stage_console("STAGE 4/4  SPZ compression for instant web streaming")
    spz_path = scene_dir / f"{name}.spz"
    exp = export_spz(tr.ply_path, spz_path, cfg.spz_target_mb_max)
    result.export = exp
    result.spz_path = spz_path
    console.print(f"{exp.source_mb:.1f} MB ply -> [bold]{exp.out_mb:.1f} MB spz[/] "
                  f"({exp.ratio:.1f}x, backend={exp.backend}, "
                  f"budget={'OK' if exp.within_budget else 'OVER'})")

    # Viewer manifest consumed by /api/scene/{id}
    manifest = {
        "name": name.replace("_", " ").title(),
        "rooms": ROOM_PRESETS,
        "created": time.time(),
        "stats": result.summary_dict(),
        "camera_start": {"pos": [0.0, 1.6, 0.0], "yaw": 0.0},
        "floorplan": {"width_m": 12.0, "depth_m": 9.0},
    }
    (scene_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    result.ok = True
    result.duration_s = time.time() - t0
    return result

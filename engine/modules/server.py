"""FastAPI asset + API server backing the Three.js walkthrough viewer.

Endpoints
---------
GET  /api/health                -> liveness probe
GET  /api/scenes                -> list available reconstructed scenes
GET  /api/scene/{id}            -> scene manifest (spz url, rooms, metadata)
POST /api/lead                  -> realtor lead-form sink (JSONL on disk)
GET  /                          -> serves the built viewer (viewer/dist) or dev shim
GET  /scenes/{id}/...           -> static streaming of .spz / textures (Range aware)

The server intentionally has zero hard dependency on GPU packages so it can
run in CI for endpoint tests.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from config.settings import PROJECT_ROOT, ROOM_PRESETS
except ImportError:  # pragma: no cover
    from settings import PROJECT_ROOT, ROOM_PRESETS  # type: ignore

OUTPUT_DIR = PROJECT_ROOT / "output"
VIEWER_DIST = PROJECT_ROOT / "viewer" / "dist"
LEADS_FILE = OUTPUT_DIR / "leads.jsonl"


# ---------------------------------------------------------------------------
class LeadForm(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    phone: str = Field(default="", max_length=40)
    email: str = Field(default="", max_length=200)
    message: str = Field(default="", max_length=4000)
    scene_id: Optional[str] = None
    timestamp: float = Field(default_factory=time.time)


def _discover_scenes() -> List[Dict[str, Any]]:
    scenes: List[Dict[str, Any]] = []
    if not OUTPUT_DIR.exists():
        return scenes
    for d in sorted(OUTPUT_DIR.iterdir()):
        if not d.is_dir():
            continue
        spz = next(iter(sorted(d.glob("*.spz"))), None)
        meta_p = d / "manifest.json"
        meta: Dict[str, Any] = {}
        if meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                meta = {}
        if spz is None and not meta:
            continue
        scenes.append({
            "id": d.name,
            "name": meta.get("name", d.name.replace("_", " ").title()),
            "spz_url": f"/scenes/{d.name}/{spz.name}" if spz else None,
            "rooms": meta.get("rooms", ROOM_PRESETS),
            "meta": meta,
        })
    return scenes


def create_app(output_dir: Optional[Path] = None,
               viewer_dist: Optional[Path] = None) -> FastAPI:
    app = FastAPI(title="Real Estate 3D Digital Twin Viewer Server", version="1.0.0")
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    out_root = Path(output_dir) if output_dir else OUTPUT_DIR
    dist = Path(viewer_dist) if viewer_dist else VIEWER_DIST

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "time": time.time(), "scenes": len(_discover_scenes())}

    @app.get("/api/scenes")
    def scenes() -> List[Dict[str, Any]]:
        return _discover_scenes()

    @app.get("/api/scene/{scene_id}")
    def scene(scene_id: str) -> Dict[str, Any]:
        for s in _discover_scenes():
            if s["id"] == scene_id:
                return s
        raise HTTPException(status_code=404, detail=f"unknown scene '{scene_id}'")

    @app.post("/api/lead")
    def lead(form: LeadForm) -> Dict[str, Any]:
        out_root.mkdir(parents=True, exist_ok=True)
        with open(LEADS_FILE if out_root == OUTPUT_DIR else
                  out_root / "leads.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(form.model_dump()) + "\n")
        return {"ok": True}

    # Scene assets (spz streams; StaticFiles supports Range requests)
    if out_root.exists():
        app.mount("/scenes", StaticFiles(directory=str(out_root)), name="scenes")

    # Built viewer at /, with a helpful placeholder when not yet built.
    if dist.exists() and (dist / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist), html=True), name="viewer")
    else:
        @app.get("/")
        def placeholder() -> JSONResponse:
            return JSONResponse({
                "message": "Viewer bundle not built yet.",
                "hint": "run `npm run build` inside viewer/ or use `python run.py --launch`",
                "scenes_api": "/api/scenes",
            })

    return app


app = create_app()  # uvicorn engine.server:app

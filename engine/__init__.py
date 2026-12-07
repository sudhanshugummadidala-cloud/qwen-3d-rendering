"""Local Pro Real Estate 3D Digital Twin Engine.

Package layout::

    engine/
      pipeline.py          # 4-stage orchestrator (ingest -> align -> train -> export)
      modules/
        ingest.py          # Stage 1: keyframes, blur filter, Real-ESRGAN upscale
        alignment.py       # Stage 2: SuperPoint+LightGlue robust SfM
        splat_train.py     # Stage 3: 3DGS training w/ mip anti-aliasing + exposure
        spz_export.py      # Stage 4: .ply -> compressed .spz web streaming
        vram.py            # 8GB VRAM budget guard / OOM recovery
        server.py          # FastAPI asset server for the viewer
"""
__version__ = "1.0.0"

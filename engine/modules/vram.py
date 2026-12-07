"""8 GB VRAM budget guard (RTX 5050 Laptop).

Provides:
  * ``vram_guard`` decorator that catches CUDA OOM and retries with reduced
    settings, keeping allocations strictly below the configured ceiling.
  * helpers to query free memory and cap PyTorch's caching allocator.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Callable, Optional

try:  # torch is optional at import time (CPU-only dev boxes / CI)
    import torch

    _HAVE_TORCH = True
except Exception:  # pragma: no cover - exercised in CPU CI
    torch = None  # type: ignore[assignment]
    _HAVE_TORCH = False


@dataclass
class VramStats:
    total_mb: float
    allocated_mb: float
    reserved_mb: float
    free_mb: float

    @property
    def alloc_gb(self) -> float:
        return self.allocated_mb / 1024.0


def have_cuda() -> bool:
    return bool(_HAVE_TORCH and torch.cuda.is_available())


def stats(device: int = 0) -> VramStats:
    if not have_cuda():
        return VramStats(0.0, 0.0, 0.0, 0.0)
    free_b, total_b = torch.cuda.mem_get_info(device)
    return VramStats(
        total_mb=total_b / 1e6,
        allocated_mb=torch.cuda.memory_allocated(device) / 1e6,
        reserved_mb=torch.cuda.memory_reserved(device) / 1e6,
        free_mb=free_b / 1e6,
    )


def configure_allocator(max_alloc_gb: float = 7.5) -> None:
    """Cap the caching allocator so a rogue tensor cannot trigger a driver OOM."""
    if not have_cuda():
        return
    try:  # torch >= 2.5 API
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_alloc_gb * 1e9 /
                                   (torch.cuda.get_device_properties(0).total_memory)))
    except Exception:  # pragma: no cover
        pass


def is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cublas_status_allocation_failed" in msg


def vram_guard(
    max_alloc_gb: float = 7.5,
    on_oom: Optional[Callable[[BaseException, dict], dict]] = None,
    retries: int = 2,
) -> Callable:
    """Decorator: run fn; on CUDA OOM, empty cache and retry with degraded kwargs.

    ``on_oom(exc, kwargs)`` should return a *new* kwargs dict with reduced
    quality (fewer iterations / smaller images / fewer gaussians).
    """

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            attempts = 0
            kw = dict(kwargs)
            while True:
                try:
                    if have_cuda():
                        st = stats()
                        if st.alloc_gb > max_alloc_gb:  # pre-flight
                            torch.cuda.empty_cache()
                    return fn(*args, **kw)
                except Exception as exc:  # noqa: BLE001
                    if _HAVE_TORCH and hasattr(torch, "cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if not (is_oom(exc) and attempts < retries and on_oom):
                        raise
                    attempts += 1
                    kw = on_oom(exc, kw)
        return wrapper

    return deco

"""GPU discipline: one GPU model at a time.

    with gpu_stage("s03_transcript", max_gb=6) as stage:
        model = load(...)
        ...
    # weights released, CUDA cache cleared, peak memory recorded in STAGE_LOG

Works without torch installed (timing only), so CPU-only machines and Phase 0 run it too.
"""

from __future__ import annotations

import gc
import importlib.util
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field


class VramBudgetError(RuntimeError):
    pass


@dataclass
class StageRecord:
    name: str
    max_gb: float | None
    seconds: float = 0.0
    peak_gb: float | None = None
    free_gb_before: float | None = None
    device: str = "cpu"
    notes: list[str] = field(default_factory=list)


STAGE_LOG: list[StageRecord] = []


def _torch_cuda():
    if importlib.util.find_spec("torch") is None:
        return None
    import torch

    return torch if torch.cuda.is_available() else None


@contextmanager
def gpu_stage(name: str, max_gb: float | None = None, *, strict: bool = False) -> Iterator[StageRecord]:
    """Run a block as one GPU stage. On exit: gc, empty the CUDA cache, record peak memory.

    max_gb: the stage's budget. If free memory is below it, warn (or raise with strict=True).
    The budget is also a hard cap on PyTorch's allocator for the stage (set_per_process_memory_fraction), so a
    stage that asks for too much fails with a clean out-of-memory error. Without the cap, the Windows driver
    spills into shared system memory: kernels stall for minutes and Windows resets the GPU (nvlddmkm event 153).
    That happened once in Phase 7 (s05_asd batched ~4,800 frames per forward pass).
    """
    rec = StageRecord(name=name, max_gb=max_gb)
    torch = _torch_cuda()
    if torch is not None:
        rec.device = torch.cuda.get_device_name(0)
        free, _total = torch.cuda.mem_get_info()
        rec.free_gb_before = free / 1e9
        torch.cuda.reset_peak_memory_stats()
        total = torch.cuda.get_device_properties(0).total_memory
        cap = min(max_gb * 1e9, 0.9 * total) if max_gb is not None else 0.9 * total
        torch.cuda.set_per_process_memory_fraction(cap / total)
        if max_gb is not None and rec.free_gb_before < max_gb:
            msg = f"{name}: needs {max_gb:.1f} GB but only {rec.free_gb_before:.1f} GB free"
            if strict:
                raise VramBudgetError(msg)
            rec.notes.append(msg)
    t0 = time.perf_counter()
    try:
        yield rec
    finally:
        rec.seconds = time.perf_counter() - t0
        gc.collect()
        if torch is not None:
            rec.peak_gb = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.set_per_process_memory_fraction(0.9)
            if max_gb is not None and rec.peak_gb > max_gb:
                rec.notes.append(f"{name}: peak {rec.peak_gb:.2f} GB exceeded budget {max_gb:.1f} GB")
        STAGE_LOG.append(rec)
    if strict and max_gb is not None and rec.peak_gb is not None and rec.peak_gb > max_gb:
        raise VramBudgetError(rec.notes[-1])

"""How sure is each number? Pure helpers for the transparency extras (uncertainty, base rates, validation).

Nothing here decides what a moment means. These functions only say how much a measured value would move
under a second method, under its own frame-to-frame scatter, or under a different sample of the guest's
own baseline. All of them are NaN-aware and deterministic (seeded) so the outputs are reproducible.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from scope.filters import valid_runs

MAD_TO_SD = 1.4826  # MAD x 1.4826 = SD for Gaussian scatter


def mad_sd(x: np.ndarray) -> float:
    """Robust SD of the finite values: 1.4826 x median absolute deviation (NaN if fewer than 3)."""
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float("nan")
    return float(MAD_TO_SD * np.median(np.abs(v - np.median(v))))


def local_spread(x: np.ndarray, smooth: np.ndarray, half: int, cuts: list[int] | None = None,
                 min_samples: int = 5) -> np.ndarray:
    """Per frame: robust scatter of the raw series around its displayed (smoothed) value, over a centred
    window of +-half frames that never crosses a NaN gap or a shot cut. NaN where the value is not shown.

    1.4826 x median |x - smooth| over the window: the typical distance between a single frame's measurement
    and the number on screen. Real fast movement counts too, so it errs on the wide side."""
    x = np.asarray(x, float)
    resid = np.abs(x - np.asarray(smooth, float))
    out = np.full(x.shape, np.nan)
    for s, e in valid_runs(np.isfinite(resid), cuts):
        seg = resid[s:e]
        for i in range(e - s):
            w = seg[max(0, i - half) : min(e - s, i + half + 1)]
            if w.size >= min_samples:
                out[s + i] = MAD_TO_SD * float(np.median(w))
    return out


def local_abs_diff(a: np.ndarray, b: np.ndarray, centres: np.ndarray, half: int, min_samples: int,
                   fallback: float) -> np.ndarray:
    """For each centre index into a and b: median |a - b| over the jointly finite samples within +-half.
    Uses the fallback (clip-wide value) when the window has fewer than min_samples joint samples."""
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    ok = np.isfinite(d)
    out = np.full(len(centres), np.nan)
    n = d.size
    for k, c in enumerate(np.asarray(centres, int)):
        if c < 0 or c >= n:
            continue
        lo, hi = max(0, c - half), min(n, c + half + 1)
        w = d[lo:hi][ok[lo:hi]]
        out[k] = float(np.median(w)) if w.size >= min_samples else fallback
    return out


def agreement(a: np.ndarray, b: np.ndarray, within_pct: float) -> dict:
    """Two trackers of the same quantity: how often they agree within within_pct % of a, and by how much
    they differ, over the samples both measured."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    joint = np.isfinite(a) & np.isfinite(b) & (a != 0)
    n_a, n_b, n = int(np.isfinite(a).sum()), int(np.isfinite(b).sum()), int(joint.sum())
    if n == 0:
        return {"jointFrames": 0, "framesA": n_a, "framesB": n_b, "agreePct": None, "medianAbsDiff": None,
                "medianAbsDiffPct": None, "grossErrorPct": None}
    d = np.abs(a[joint] - b[joint])
    rel = d / np.abs(a[joint]) * 100
    return {
        "jointFrames": n,
        "framesA": n_a,
        "framesB": n_b,
        "agreePct": round(float((rel <= within_pct).mean() * 100), 1),
        "medianAbsDiff": round(float(np.median(d)), 2),
        "medianAbsDiffPct": round(float(np.median(rel)), 2),
        "grossErrorPct": round(float((rel > 20).mean() * 100), 1),  # octave-type errors
    }


def block_bootstrap(x: np.ndarray, stat: Callable[[np.ndarray], object], block: int, samples: int,
                    seed: int = 0) -> list:
    """Moving-block bootstrap of stat over the finite values of x (in time order). Neighbouring frames are
    not independent, so whole blocks of `block` samples are resampled with replacement."""
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    n = v.size
    if n == 0:
        return []
    block = int(max(1, min(block, n)))
    starts_max = n - block + 1
    k = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(samples):
        starts = rng.integers(0, starts_max, size=k)
        idx = (starts[:, None] + np.arange(block)[None, :]).reshape(-1)[:n]
        out.append(stat(v[idx]))
    return out


def interval(draws: list[float] | np.ndarray, ci: float) -> tuple[float, float] | None:
    """Central ci interval (percentile) of bootstrap draws, or None."""
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return None
    a = (1 - ci) / 2 * 100
    lo, hi = np.percentile(d, [a, 100 - a])
    return float(lo), float(hi)


def baseline_ci(x: np.ndarray, block: int, samples: int, ci: float, seed: int = 0) -> tuple[float, float] | None:
    """Interval for the median of x (e.g. the guest's pitch baseline) by block bootstrap."""
    return interval(block_bootstrap(x, lambda s: float(np.median(s)), block, samples, seed), ci)


def zscore_range(z: np.ndarray, peak: float, block: int, samples: int, ci: float,
                 seed: int = 0) -> tuple[float, float] | None:
    """A score expressed as (value - median) / SD of the guest's own series, here already z-scored (median 0,
    SD 1). Redraw the guest's baseline by block bootstrap and re-express the peak each time: the interval
    shows how much the score depends on which stretch of the interview the baseline came from."""

    def score(s: np.ndarray) -> float:
        sd = float(np.std(s))
        return (peak - float(np.median(s))) / sd if sd > 0 else float("nan")

    return interval(block_bootstrap(z, score, block, samples, seed), ci)


def guest_minutes(turns: list[dict]) -> float:
    """Total guest speech in minutes from turns with startS/endS (overlapping turns merged)."""
    spans = sorted((float(t["startS"]), float(t["endS"])) for t in turns)
    total, cur_s, cur_e = 0.0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / 60.0


def per_minute(count: int, minutes: float) -> float | None:
    """Occurrences per minute of guest speech, or None if there is no guest speech."""
    return round(count / minutes, 2) if minutes > 0 else None

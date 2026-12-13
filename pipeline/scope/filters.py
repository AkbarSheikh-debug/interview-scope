"""NaN-aware smoothing over runs of valid frames (a run ends at a NaN gap or a shot cut)."""

from __future__ import annotations

import math

import numpy as np


def valid_runs(valid: np.ndarray, cuts: list[int] | None = None) -> list[tuple[int, int]]:
    """[start, end) runs of True, also split at the given cut frame indices."""
    v = valid.astype(bool).copy()
    out = []
    i, n = 0, v.size
    cut_set = set(cuts or [])
    while i < n:
        if not v[i]:
            i += 1
            continue
        j = i + 1
        while j < n and v[j] and j not in cut_set:
            j += 1
        out.append((i, j))
        i = j
    return out


def _alpha(cutoff: np.ndarray | float, fps: float) -> np.ndarray | float:
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau * fps)


def one_euro(x: np.ndarray, fps: float, min_cutoff: float, beta: float, d_cutoff: float,
             cuts: list[int] | None = None) -> np.ndarray:
    """One Euro filter (Casiez et al. 2012) along axis 0 of x [T, ...], restarted at NaN gaps and cuts.

    Low cutoff when still (no jitter), higher cutoff when moving (little lag).
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    flat = x.reshape(x.shape[0], -1)
    oflat = out.reshape(x.shape[0], -1)
    valid = ~np.isnan(flat).any(axis=1)
    a_d = _alpha(d_cutoff, fps)
    for s, e in valid_runs(valid, cuts):
        prev = flat[s].copy()
        dprev = np.zeros_like(prev)
        oflat[s] = prev
        for t in range(s + 1, e):
            dx = (flat[t] - prev) * fps
            dprev = a_d * dx + (1 - a_d) * dprev
            a = _alpha(min_cutoff + beta * np.abs(dprev), fps)
            prev = a * flat[t] + (1 - a) * prev
            oflat[t] = prev
    return out


def moving_mean(x: np.ndarray, half: int, cuts: list[int] | None = None) -> np.ndarray:
    """Centred moving mean of a 1-D series within valid runs (NaN stays NaN)."""
    out = np.full(x.shape, np.nan)
    for s, e in valid_runs(~np.isnan(x), cuts):
        seg = x[s:e]
        cs = np.concatenate([[0.0], np.cumsum(seg)])
        idx = np.arange(e - s)
        a = np.clip(idx - half, 0, e - s)
        b = np.clip(idx + half + 1, 0, e - s)
        out[s:e] = (cs[b] - cs[a]) / (b - a)
    return out


def rolling_std(x: np.ndarray, half: int) -> np.ndarray:
    """Centred rolling standard deviation, NaN-aware (needs >= 3 valid samples)."""
    n = x.size
    out = np.full(n, np.nan)
    for i in range(n):
        seg = x[max(0, i - half) : i + half + 1]
        seg = seg[~np.isnan(seg)]
        if seg.size >= 3 and not np.isnan(x[i]):
            out[i] = float(seg.std())
    return out

"""Per-clip feature matrix for the learned moment picker (Phase 9).

Built only from files s11 already reads (face_channels.npz, motion.npz, body.npz, audio.json, transcript.json,
guest.json, ingest.json), so training on reviewed clips and inference inside s11 see the same inputs. Every feature
is relative to the guest's own baseline (median, robust scale), so the model compares a moment with the rest of the
same answer, not with other speakers or framings. Fast-profile channels only: one model serves both profiles.

Sampled at `picker.rate_hz` on the grid t_k = k / rate_hz. Missing values become 0 and each source has a
visibility flag, so the model can tell "no face" from "neutral face".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FEATURES: tuple[str, ...] = (
    "face_visible", "landmark_conf", "brow_raise", "brow_raise_vel", "smile", "palms_open", "tilt_dev", "tilt_vel",
    "yaw_dev", "pitch_dev", "roll_vel", "mouth_flow", "voiced", "f0_rel", "f0_vel", "level", "syllable_rate",
    "guest_speaking", "other_speaking", "hedge", "disfluency", "word_peak_rel", "quiet",
)


def _robust(x: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD) over the finite values; NaN stays NaN."""
    f = x[np.isfinite(x)]
    if f.size < 10:
        return np.full_like(x, np.nan)
    med = np.median(f)
    mad = 1.4826 * np.median(np.abs(f - med))
    return (x - med) / max(mad, 1e-3 * max(1.0, abs(med)))


def _resample(x: np.ndarray, src_rate: float, t: np.ndarray) -> np.ndarray:
    """Mean of the source samples in each output bin [t, t + 1/rate); NaN where none is finite."""
    if t.size == 0:
        return np.zeros(0, np.float32)
    step = t[1] - t[0] if t.size > 1 else 1.0
    idx = np.floor(np.arange(x.size) / src_rate / step).astype(int)
    keep = np.isfinite(x) & (idx < t.size)
    s = np.bincount(idx[keep], weights=x[keep], minlength=t.size)
    n = np.bincount(idx[keep], minlength=t.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _vel(x: np.ndarray, rate: float) -> np.ndarray:
    v = np.full_like(x, np.nan)
    v[1:] = (x[1:] - x[:-1]) * rate
    return v


def _spans(t: np.ndarray, spans: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(t.size, np.float32)
    step = t[1] - t[0] if t.size > 1 else 1.0
    for s, e in spans:
        m[(t + step > s) & (t < e)] = 1.0
    return m


def cache_features(cache: Path, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """(X [T, len(FEATURES)] float32, t [T] seconds) for one analysed clip's cache folder."""
    rj = lambda n: json.loads((cache / n).read_text(encoding="utf-8"))  # noqa: E731
    ingest, audio, guest = rj("ingest.json"), rj("audio.json"), rj("guest.json")
    words = rj("transcript.json")["words"]
    face = np.load(cache / "face_channels.npz")
    motion = np.load(cache / "motion.npz")
    body = np.load(cache / "body.npz")
    fps, dur = float(ingest["fps"]), float(ingest["durationS"])
    t = np.arange(int(dur * rate_hz)) / rate_hz
    v = lambda x: _resample(np.asarray(x, np.float64), fps, t)  # noqa: E731
    hop = float(audio["hopS"])
    a = lambda x: _resample(np.array([np.nan if y is None else y for y in x], np.float64), 1 / hop, t)  # noqa: E731

    vis = v(np.isfinite(face["face_w"]).astype(float))
    tilt = v(face["lens_tilt_deg"])
    brow = v(face["brow_raise"])
    f0 = a(audio["f0Hz"])
    base = float(audio.get("baselineHz") or np.nan)
    f0_rel = np.log2(f0 / base) if np.isfinite(base) else np.full_like(f0, np.nan)
    g = guest["guestSpeakerId"]
    sp = guest["wordSpeakers"]
    gw = [(w["startS"], w["endS"]) for w, s in zip(words, sp, strict=True) if s == g]
    ow = [(w["startS"], w["endS"]) for w, s in zip(words, sp, strict=True) if s != g]
    hedge = [(w["startS"], w["endS"]) for w, s in zip(words, sp, strict=True) if s == g and w.get("isHedge")]
    disf = [(w["startS"], w["endS"]) for w, s in zip(words, sp, strict=True) if s == g and w.get("isDisfluency")]
    peak = np.zeros(t.size, np.float32)
    if np.isfinite(base):
        for w, s, p in zip(words, sp, audio["wordPeakF0Hz"], strict=True):
            if s == g and p:
                m = _spans(t, [(w["startS"], w["endS"])]) > 0
                peak[m] = np.maximum(peak[m], np.log2(p / base))
    quiet = _spans(t, [(q["startS"], q["endS"]) for q in audio["quietIntervals"]])

    cols = {
        "face_visible": vis,
        "landmark_conf": v(face["landmark_conf"]),
        "brow_raise": brow,
        "brow_raise_vel": _vel(brow, rate_hz),
        "smile": v(face["smile"]),
        "palms_open": v(body["palms_open_score"]),
        "tilt_dev": np.abs(_robust(tilt)),
        "tilt_vel": _vel(tilt, rate_hz) / 10.0,
        "yaw_dev": _robust(v(face["head_yaw_deg"])),
        "pitch_dev": _robust(v(face["head_pitch_deg"])),
        "roll_vel": _vel(v(face["head_roll_deg"]), rate_hz) / 10.0,
        "mouth_flow": _robust(v(motion["mouth_flow_iod_s"])),
        "voiced": np.isfinite(f0).astype(np.float32),
        "f0_rel": f0_rel,
        "f0_vel": _vel(f0_rel, rate_hz),
        "level": (a(audio["levelDbfs"]) + 40.0) / 20.0,
        "syllable_rate": a(audio["syllableRate"]) / 5.0,
        "guest_speaking": _spans(t, gw),
        "other_speaking": _spans(t, ow),
        "hedge": _spans(t, hedge),
        "disfluency": _spans(t, disf),
        "word_peak_rel": peak,
        "quiet": quiet,
    }
    X = np.stack([np.clip(np.nan_to_num(cols[n], nan=0.0, posinf=0.0, neginf=0.0), -10, 10) for n in FEATURES], 1)
    return X.astype(np.float32), t

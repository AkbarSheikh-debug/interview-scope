"""`scope validate`: how accurate are the measurements, and where do they break?

Each test checks a measurement against something known. None of them checks what a measurement *means*: there is
no ground truth for that here, and the player never claims one.

1. pitch_synthetic: voice-like signals with a known F0 contour (two voice ranges, formants, an unvoiced fricative
   gap), clean, with white and pink noise, through an Opus codec and a telephone band. Each tracker runs through
   the pipeline's own two-pass range and octave clean-up (s06). Errors in % of the true F0, voicing recall and
   false voicing.
2. pitch_agreement: on every analysed real clip, how often the primary tracker and an independent second tracker
   agree (s06b_quality), and how wide the guest's baseline interval is.
3. tilt_rotation: real guest frames from each analysed clip, rotated by known angles. Lens tilt must change by
   exactly that angle; the error is the measurement's own.
4. robustness: the same frames after JPEG compression, downscaling and blur. How far lens tilt, the brow score (in
   the guest's own SDs) and mouth motion move when only the picture quality changes.
5. aflw2000: AFLW2000-3D (research use only): lens tilt and MediaPipe's 3-D roll against annotated head roll, by
   how far the head is turned. Only with the dataset present (`--download-datasets` fetches it).
6. disfa: DISFA (licensed per request): the brow score against human-coded AU1+AU2 intensity, and the smile score
   against AU12. Only when validation.datasets.disfa_dir points at it.

Writes debug/validation/report.json and report.html, and docs/VALIDATION.md.
"""

from __future__ import annotations

import html
import json
import math
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from scope import REPO_ROOT
from scope.config import Config

SECTIONS = ("pitch_synthetic", "pitch_agreement", "tilt_rotation", "robustness", "aflw2000", "disfa")
SR = 16000


def _r(v: float | None, nd: int = 2) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _not_run(reason: str) -> dict:
    return {"status": "not run", "reason": reason}


# =============================================================================================== pitch (synthetic)
def _resonate(x: np.ndarray, freq: float, bw: float, sr: int) -> np.ndarray:
    from scipy.signal import lfilter

    r = math.exp(-math.pi * bw / sr)
    a = [1.0, -2 * r * math.cos(2 * math.pi * freq / sr), r * r]
    return lfilter([1 - r], a, x)


def synth_utterance(lo: float, hi: float, dur: float, seed: int, hop: float = 0.01,
                    creak: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A voice-like test signal with a known F0: a rise-fall phrase, an unvoiced 's' gap, then a falling phrase with
    vibrato. Harmonic source (1/k rolloff) through three vowel formants. Returns (audio at 16 kHz, F0 per hop).

    creak > 0 makes the last third of each phrase creaky, as speakers often are at phrase ends: every other cycle
    is weaker by that fraction (a subharmonic at F0/2, the classic cause of octave errors) and periods jitter 3%.
    The true F0 is still the cycle rate."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = np.full(n, np.nan)
    a1, b1 = 0.12, 0.12 + 0.42 * dur
    a2, b2 = b1 + 0.22 * dur, dur - 0.12
    p1, p2 = (t >= a1) & (t < b1), (t >= a2) & (t < b2)
    u = (t[p1] - a1) / (b1 - a1)
    f0[p1] = lo + (hi - lo) * 0.5 * (1 - np.cos(2 * np.pi * u))
    v = (t[p2] - a2) / (b2 - a2)
    f0[p2] = (hi * 0.85 + (lo * 1.05 - hi * 0.85) * v) * (1 + 0.02 * np.sin(2 * np.pi * 5.5 * t[p2]))
    f0 *= 1 + 0.003 * np.convolve(rng.standard_normal(n), np.ones(200) / 200, mode="same")  # slow jitter
    voiced = np.isfinite(f0)
    creaky = np.zeros(n, bool)
    if creak > 0:
        creaky = (p1 & (t >= b1 - (b1 - a1) / 3)) | (p2 & (t >= b2 - (b2 - a2) / 3))
        f0 = np.where(creaky, f0 * (1 + 0.03 * np.convolve(rng.standard_normal(n), np.ones(40) / 40, mode="same")
                                    * np.sqrt(40)), f0)
    phase = 2 * np.pi * np.cumsum(np.where(voiced, f0, 0.0)) / SR
    src = np.zeros(n)
    for k in range(1, int(3800 / lo) + 1):
        src += np.where(voiced & (k * np.nan_to_num(f0) < 3800), np.sin(k * phase) / k, 0.0)
    if creak > 0:  # alternate strong and weak cycles: a subharmonic at F0/2
        src *= np.where(creaky, 1 - creak * (0.5 + 0.5 * np.cos(phase / 2)), 1.0)
    env = np.zeros(n)
    fade = int(0.02 * SR)
    for a, b in ((a1, b1), (a2, b2)):
        i0, i1 = int(a * SR), int(b * SR)
        e = np.ones(i1 - i0)
        e[:fade] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
        e[-fade:] = e[:fade][::-1]
        env[i0:i1] = e * (0.85 + 0.15 * np.sin(np.linspace(0, 3 * np.pi, i1 - i0)))
    y = src * env
    y = sum(_resonate(y, f, bw, SR) * g for f, bw, g in ((700, 80, 1.0), (1220, 90, 0.6), (2600, 120, 0.3)))
    # an unvoiced fricative in the gap: false voicing shows up here
    g0, g1 = int((b1 + 0.05) * SR), int((a2 - 0.05) * SR)
    from scipy.signal import butter, sosfilt

    fric = sosfilt(butter(4, [3500, 7000], btype="band", fs=SR, output="sos"), rng.standard_normal(g1 - g0))
    y[g0:g1] += fric * 0.15 * np.max(np.abs(y)) / (np.max(np.abs(fric)) + 1e-9)
    y = 0.6 * y / (np.max(np.abs(y)) + 1e-9)
    grid = np.arange(int(dur / hop)) * hop
    truth = np.interp(grid, t, np.nan_to_num(f0, nan=0.0))
    vg = np.interp(grid, t, voiced.astype(float)) > 0.999
    truth[~vg] = np.nan
    return y.astype(np.float32), truth


def add_noise(x: np.ndarray, snr_db: float, seed: int, pink: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(x.size)
    if pink:
        spec = np.fft.rfft(noise)
        f = np.fft.rfftfreq(x.size, 1 / SR)
        spec[1:] /= np.sqrt(f[1:])
        noise = np.fft.irfft(spec, x.size)
    sig = x[np.abs(x) > 1e-4]
    p_sig = float(np.mean(sig**2)) if sig.size else 1e-6
    noise *= math.sqrt(p_sig / (10 ** (snr_db / 10)) / float(np.mean(noise**2)))
    return (x + noise).astype(np.float32)


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def opus_roundtrip(x: np.ndarray, bitrate: str) -> np.ndarray:
    """Encode to Opus at `bitrate` and decode back to 16 kHz (as a streamed or recorded interview would be)."""
    import soundfile as sf

    with tempfile.TemporaryDirectory() as d:
        src, enc, dec = Path(d) / "a.wav", Path(d) / "a.ogg", Path(d) / "b.wav"
        sf.write(src, x, SR)
        subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "libopus",
                        "-b:a", bitrate, str(enc)], check=True)
        subprocess.run([_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(enc), "-ar", str(SR),
                        "-ac", "1", str(dec)], check=True)
        y, _ = sf.read(dec, dtype="float32")
    out = np.zeros_like(x)
    m = min(x.size, y.size)
    out[:m] = y[:m]
    return out


def phone_band(x: np.ndarray) -> np.ndarray:
    """8 kHz telephone band (300-3400 Hz), back at 16 kHz."""
    from scipy.signal import butter, resample_poly, sosfilt

    y = resample_poly(x, 1, 2)
    y = sosfilt(butter(4, [300, 3400], btype="band", fs=8000, output="sos"), y)
    return resample_poly(y, 2, 1)[: x.size].astype(np.float32)


def pipeline_f0(tracker: str, x: np.ndarray, cfg: Config) -> np.ndarray:
    """F0 exactly as s06 measures it: two-pass range, the tracker, then the octave clean-up."""
    from scope.stages.s06_audio import auto_range, drop_islands, octave_ambiguous, remove_octave_jumps, track_pitch

    ac = cfg.audio
    hop = ac.hop_s
    n = int(round(x.size / SR / hop))
    first = track_pitch(tracker, x, SR, hop, n, *ac.first_pass_range_hz)
    vals = first[~np.isnan(first)]
    floor, ceiling = auto_range(vals, ac) if vals.size >= ac.min_voiced_frames else ac.first_pass_range_hz
    f0 = track_pitch(tracker, x, SR, hop, n, floor, ceiling)
    ref = float(np.nanmedian(f0)) if np.isfinite(f0).any() else floor
    amb = (octave_ambiguous(x, SR, hop, n, floor, ceiling, ac.octave_check_above * ref, ac.octave_half_strength)
           if tracker == "parselmouth" else None)
    f0, _ = remove_octave_jumps(f0, ac.octave_jump_ratio, max(1, int(round(ac.octave_window_s / hop))),
                                ac.octave_step_ratio, amb)
    f0, _ = drop_islands(f0, max(1, int(round(ac.octave_island_max_s / hop))),
                         max(1, int(round(ac.octave_island_context_s / hop))), ac.octave_step_ratio)
    return f0


def edge_guard(truth: np.ndarray, guard: int) -> tuple[np.ndarray, np.ndarray]:
    """Frames to score: voiced (unvoiced) frames at least `guard` frames from any voicing change."""
    v = np.isfinite(truth)
    change = np.zeros(v.size, bool)
    idx = np.flatnonzero(np.diff(v.astype(int))) + 1
    for i in idx:
        change[max(0, i - guard) : i + guard] = True
    return v & ~change, ~v & ~change


def pitch_errors(truth: np.ndarray, est: np.ndarray, guard: int, gross_pct: float) -> dict:
    m = min(truth.size, est.size)
    truth, est = truth[:m], est[:m]
    ev_v, ev_u = edge_guard(truth, guard)
    hit = ev_v & np.isfinite(est)
    rel = np.abs(est[hit] - truth[hit]) / truth[hit] * 100
    return {
        "voicedFrames": int(ev_v.sum()),
        "voicingRecallPct": _r(hit.sum() / max(1, ev_v.sum()) * 100, 1),
        "falseVoicingPct": _r(np.isfinite(est[ev_u]).sum() / max(1, ev_u.sum()) * 100, 1),
        "medianErrPct": _r(np.median(rel), 2) if rel.size else None,
        "p95ErrPct": _r(np.percentile(rel, 95), 2) if rel.size else None,
        "grossErrPct": _r((rel > gross_pct).mean() * 100, 1) if rel.size else None,
    }


def _available(tracker: str) -> str | None:
    try:
        if tracker == "swiftf0":
            import swift_f0  # noqa: F401
        elif tracker == "pyin":
            import librosa  # noqa: F401
        else:
            import parselmouth  # noqa: F401
    except ImportError as e:
        return f"{tracker} not installed ({e.name})"
    return None


def pitch_synthetic(cfg: Config, log: Callable[[str], None]) -> dict:
    vc = cfg.validation.pitch
    utts = [(lo, hi, seed) for lo, hi in vc.ranges_hz for seed in (1, 2, 3)]
    conds: list[tuple[str, Callable[[np.ndarray, int], np.ndarray]]] = [("clean", lambda x, s: x)]
    conds += [(f"white {db:g} dB", lambda x, s, db=db: add_noise(x, db, s)) for db in vc.snr_db]
    conds += [(f"pink {vc.pink_snr_db:g} dB", lambda x, s: add_noise(x, vc.pink_snr_db, s, pink=True)),
              (f"Opus {vc.opus_bitrate}", lambda x, s: opus_roundtrip(x, vc.opus_bitrate)),
              ("phone band", lambda x, s: phone_band(x))]
    conds.append(("creaky phrase ends", lambda x, s: x))  # different source signal, see below
    signals = {u: synth_utterance(u[0], u[1], vc.utterance_s, u[2], cfg.audio.hop_s) for u in utts}
    creaky = {u: synth_utterance(u[0], u[1], vc.utterance_s, u[2], cfg.audio.hop_s, creak=vc.creak) for u in utts}
    guard = int(round(vc.guard_s / cfg.audio.hop_s))
    trackers, results = {}, []
    for tr in vc.trackers:
        why = _available(tr)
        trackers[tr] = why or "ok"
        if why:
            continue
        for name, fn in conds:
            pooled_t, pooled_e = [], []
            for (_lo, _hi, seed), (x, truth) in (creaky if name == "creaky phrase ends" else signals).items():
                est = pipeline_f0(tr, fn(x, seed), cfg)
                pooled_t.append(truth)
                pooled_e.append(est[: truth.size] if est.size >= truth.size
                                else np.concatenate([est, np.full(truth.size - est.size, np.nan)]))
            row = pitch_errors(np.concatenate(pooled_t), np.concatenate(pooled_e), guard, vc.gross_error_pct)
            results.append({"tracker": tr, "condition": name, **row})
            log(f"  pitch {tr:12s} {name:14s} median {row['medianErrPct']}%  gross {row['grossErrPct']}%  "
                f"recall {row['voicingRecallPct']}%")
    return {"status": "ok", "trackers": trackers, "utterances": len(utts), "rangesHz": vc.ranges_hz,
            "grossErrorPct": vc.gross_error_pct, "results": results}


# =============================================================================================== real clips
def analysed_clips(cfg: Config, ids: list[str] | None) -> list[Path]:
    """Analysed clips for the real-clip tests: the given cache ids, else every analysed clip from fixtures/real/
    (synthetic fixtures such as the TTS speech clip are not real interviews and would skew the numbers)."""
    from scope.fixtures import REAL_DIR

    root = cfg.resolve(cfg.paths.cache)
    out = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        if not ((d / "quality.json").exists() and (d / "face_channels.npz").exists() and (d / "working.mp4").exists()):
            continue
        if ids:
            if d.name in ids:
                out.append(d)
            continue
        try:
            clip = Path(json.loads((d / "job.json").read_text(encoding="utf-8"))["clip"])
        except (OSError, KeyError, ValueError):
            continue
        if clip.parent.resolve() == REAL_DIR.resolve():
            out.append(d)
    return out


def _clip_name(d: Path) -> str:
    try:
        return Path(json.loads((d / "job.json").read_text(encoding="utf-8"))["clip"]).name
    except (OSError, KeyError, ValueError):
        return d.name


def pitch_agreement(clips: list[Path]) -> dict:
    if not clips:
        return _not_run("no analysed clips with quality.json (run `scope analyze` first)")
    rows = []
    for d in clips:
        q = json.loads((d / "quality.json").read_text(encoding="utf-8"))
        p, t = q["pitch"], q["tilt"]
        ci = p.get("baselineCi")
        rows.append({"clip": _clip_name(d), "clipId": d.name, "tracker": p["tracker"],
                     "crosscheck": p["crosscheck"], "jointFrames": p["jointFrames"], "agreePct": p["agreePct"],
                     "grossErrorPct": p.get("grossErrorPct"),
                     "medianAbsDiffHz": p["medianAbsDiff"], "medianAbsDiffPct": p.get("medianAbsDiffPct"),
                     "baselineHz": p["baselineHz"], "baselineCiWidthHz": _r(ci[1] - ci[0], 1) if ci else None,
                     "tiltMedianUncDeg": t["medianUncDeg"], "highYawPct": t["highYawPct"],
                     "mouthMedianUncPxFr": q["mouth"]["medianUncPxFr"]})
    return {"status": "ok", "results": rows}


def pick_frames(d: Path, cfg: Config) -> list[int]:
    """Guest frames for the face tests: confident landmarks, near-frontal, previous frame also tracked (for
    mouth flow), not on a cut, spread evenly over the clip."""
    ch = np.load(d / "face_channels.npz")
    cuts = set(json.loads((d / "shots_raw.json").read_text(encoding="utf-8"))["cuts"])
    conf = np.nan_to_num(ch["landmark_conf"], nan=0.0)
    yaw = np.nan_to_num(ch["head_yaw_deg"], nan=90.0)
    ok = (conf >= cfg.face.min_landmark_conf) & (np.abs(yaw) <= cfg.validation.face.max_yaw_deg)
    ok &= np.isfinite(ch["mouth_cx"]) & np.isfinite(ch["iod_px"])
    ok[1:] &= ok[:-1].copy()
    ok[0] = False
    idx = [i for i in np.flatnonzero(ok) if i not in cuts]
    k = cfg.validation.face.frames
    if len(idx) <= k:
        return idx
    return [idx[int(round(j))] for j in np.linspace(0, len(idx) - 1, k)]


def _read_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    from scope.video import frames

    out = {}
    last = max(wanted)
    for i, rgb in frames(path, "rgb24"):
        if i in wanted:
            out[i] = rgb
        if i >= last:
            break
    return out


def _crop(rgb: np.ndarray, cx: float, cy: float, side: int) -> tuple[np.ndarray, tuple[int, int]]:
    import cv2

    pad = side
    big = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    x0, y0 = int(round(cx - side / 2)) + pad, int(round(cy - side / 2)) + pad
    return big[y0 : y0 + side, x0 : x0 + side].copy(), (x0 - pad, y0 - pad)


class FaceReader:
    """MediaPipe in still-image mode: lens tilt, 3-D roll, yaw, brow and smile scores of the largest face."""

    def __init__(self) -> None:
        from scope.stages.s07_face import make_landmarker

        self.lmk = make_landmarker(1, video=False)

    def close(self) -> None:
        self.lmk.close()

    def read(self, rgb: np.ndarray) -> dict | None:
        from scope.stages.s07_face import detect_image
        from scope.stages.s07_guest import LEFT_EYE, RIGHT_EYE, head_angles

        dets = detect_image(self.lmk, rgb)
        if not dets:
            return None
        d = max(dets, key=lambda e: float(np.ptp(e["lm"][:, 0]) * np.ptp(e["lm"][:, 1])))
        lm = d["lm"]
        el, er = lm[list(LEFT_EYE)].mean(axis=0), lm[list(RIGHT_EYE)].mean(axis=0)
        bs = dict(zip(d["bs_names"], d["bs"].tolist(), strict=True))
        yaw, _, roll = head_angles(d["mat"])
        return {"tilt": math.degrees(math.atan2(er[1] - el[1], er[0] - el[0])), "roll": roll, "yaw": yaw,
                "brow": bs["browInnerUp"] + (bs["browOuterUpLeft"] + bs["browOuterUpRight"]) / 2,
                "smile": (bs["mouthSmileLeft"] + bs["mouthSmileRight"]) / 2, "iod": float(np.hypot(*(er - el)))}


def _stats(v: list[float]) -> dict:
    a = np.abs(np.asarray(v, float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "mae": None, "p95": None, "max": None}
    return {"n": int(a.size), "mae": _r(a.mean(), 3), "p95": _r(np.percentile(a, 95), 3), "max": _r(a.max(), 3)}


def tilt_rotation(clips: list[Path], cfg: Config, reader: FaceReader, log: Callable[[str], None]) -> dict:
    import cv2

    if not clips:
        return _not_run("no analysed clips")
    angles = cfg.validation.face.rotations_deg
    per_clip, all_err, all_roll_err, misses = [], [], [], 0
    by_angle: dict[float, list[float]] = {a: [] for a in angles}
    for d in clips:
        ch = np.load(d / "face_channels.npz")
        idx = pick_frames(d, cfg)
        imgs = _read_frames(d / "working.mp4", set(idx))
        errs, roll_errs = [], []
        for i in idx:
            side = int(2.4 * max(ch["face_w"][i], ch["face_h"][i]))
            crop, _ = _crop(imgs[i], ch["face_x"][i] + ch["face_w"][i] / 2, ch["face_y"][i] + ch["face_h"][i] / 2,
                            side)
            base = reader.read(crop)
            if base is None:
                misses += 1
                continue
            for a in angles:
                m = cv2.getRotationMatrix2D((side / 2, side / 2), a, 1.0)  # + = counterclockwise on screen
                rot = cv2.warpAffine(crop, m, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                r = reader.read(rot)
                if r is None:
                    misses += 1
                    continue
                e = (r["tilt"] - base["tilt"]) - (-a)  # lens tilt: + = clockwise, so it must change by -a
                errs.append(e)
                by_angle[a].append(e)
                roll_errs.append((r["roll"] - base["roll"]) - (-a))
        all_err += errs
        all_roll_err += roll_errs
        per_clip.append({"clip": _clip_name(d), "frames": len(idx), "lensTilt": _stats(errs),
                         "roll3d": _stats(roll_errs)})
        log(f"  rotation {_clip_name(d)}: lens tilt MAE {per_clip[-1]['lensTilt']['mae']}°, "
            f"3-D roll MAE {per_clip[-1]['roll3d']['mae']}°")
    return {"status": "ok", "anglesDeg": angles, "lensTilt": _stats(all_err), "roll3d": _stats(all_roll_err),
            "byAngle": {f"{a:g}": _stats(v) for a, v in by_angle.items()}, "missedDetections": misses,
            "perClip": per_clip}


def _degrade(img: np.ndarray, kind: str, value: float) -> np.ndarray:
    import cv2

    if kind == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(value)])
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if kind == "downscale":
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(8, int(w * value)), max(8, int(h * value))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), value)


def robustness(clips: list[Path], cfg: Config, reader: FaceReader, log: Callable[[str], None]) -> dict:
    import cv2

    from scope.stages.s08_motion import flow_magnitude, mouth_box

    if not clips:
        return _not_run("no analysed clips")
    fc = cfg.validation.face
    kinds = [("jpeg", fc.jpeg_quality, f"JPEG q{fc.jpeg_quality}")]
    kinds += [("downscale", s, f"{s:g}x resolution") for s in fc.downscale]
    kinds += [("blur", fc.blur_sigma, f"blur sigma {fc.blur_sigma:g}")]
    acc: dict[str, dict[str, list[float]]] = {k[2]: {"tilt": [], "browSd": [], "mouth": [], "mouthRel": []}
                                              for k in kinds}
    for d in clips:
        ch = np.load(d / "face_channels.npz")
        face = json.loads((d / "face.json").read_text(encoding="utf-8"))
        brow_sd = float(face["baselines"]["browSd"])
        idx = pick_frames(d, cfg)
        imgs = _read_frames(d / "working.mp4", set(idx) | {i - 1 for i in idx})
        for i in idx:
            side = int(2.4 * max(ch["face_w"][i], ch["face_h"][i]))
            cx, cy = ch["face_x"][i] + ch["face_w"][i] / 2, ch["face_y"][i] + ch["face_h"][i] / 2
            cur, (ox, oy) = _crop(imgs[i], cx, cy, side)
            prev, _ = _crop(imgs[i - 1], cx, cy, side)
            box = mouth_box(float(ch["mouth_cx"][i]) - ox, float(ch["mouth_cy"][i]) - oy, float(ch["iod_px"][i]),
                            cfg.motion.mouth_box_iod, side, side)
            base = reader.read(cur)
            gray = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)  # noqa: E731
            flow0 = flow_magnitude(gray(prev), gray(cur), box, cfg.motion.farneback) if box else float("nan")
            for kind, value, name in kinds:
                dc = _degrade(cur, kind, value)
                r = reader.read(dc)
                if base is not None and r is not None:
                    acc[name]["tilt"].append(r["tilt"] - base["tilt"])
                    acc[name]["browSd"].append((r["brow"] - base["brow"]) / brow_sd)
                if box:
                    f1 = flow_magnitude(gray(_degrade(prev, kind, value)), gray(dc), box, cfg.motion.farneback)
                    acc[name]["mouth"].append(f1 - flow0)
                    if flow0 > 0.2:
                        acc[name]["mouthRel"].append((f1 - flow0) / flow0 * 100)
        log(f"  robustness {_clip_name(d)}: {len(idx)} frames")
    rows = [{"degradation": name, "tiltDeg": _stats(v["tilt"]), "browSd": _stats(v["browSd"]),
             "mouthPxFr": _stats(v["mouth"]), "mouthRelPct": _stats(v["mouthRel"])} for name, v in acc.items()]
    return {"status": "ok", "clips": [_clip_name(d) for d in clips], "browRaiseSd": cfg.candidates.brow_raise_sd,
            "results": rows}


# =============================================================================================== datasets
def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    root = dest.resolve()
    for m in zf.infolist():
        target = (dest / m.filename).resolve()
        if not str(target).startswith(str(root)):
            raise RuntimeError(f"unsafe path in archive: {m.filename}")
    zf.extractall(dest)


def fetch_aflw2000(cfg: Config, log: Callable[[str], None]) -> Path:
    import shutil
    import urllib.request

    base = cfg.resolve(cfg.validation.datasets.dir) / "aflw2000"
    folder = base / "AFLW2000"
    if folder.exists() and any(folder.glob("*.mat")):
        return folder
    base.mkdir(parents=True, exist_ok=True)
    z = base / "AFLW2000-3D.zip"
    if not z.exists():
        log(f"  downloading AFLW2000-3D (research use only) to {z.relative_to(REPO_ROOT).as_posix()}")
        req = urllib.request.Request(cfg.validation.datasets.aflw2000_url, headers={"User-Agent": "InterviewScope/0.1"})
        tmp = z.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(z)
    with zipfile.ZipFile(z) as zf:
        _safe_extract(zf, base)
    return folder


def aflw2000(cfg: Config, reader: FaceReader, download: bool, log: Callable[[str], None]) -> dict:
    from scipy.io import loadmat

    folder = cfg.resolve(cfg.validation.datasets.dir) / "aflw2000" / "AFLW2000"
    if download:
        try:
            folder = fetch_aflw2000(cfg, log)
        except Exception as e:  # noqa: BLE001 (network or archive trouble: report, do not fail the rest)
            return _not_run(f"download failed: {e}")
    mats = sorted(folder.glob("*.mat")) if folder.exists() else []
    if not mats:
        return _not_run("AFLW2000-3D not present (scope validate --download-datasets; research use only)")
    import cv2

    rows = []
    for m in mats[: cfg.validation.datasets.aflw2000_max_images]:
        img = cv2.imread(str(m.with_suffix(".jpg")))
        if img is None:
            continue
        pose = np.asarray(loadmat(str(m))["Pose_Para"]).reshape(-1)
        pitch, yaw, roll = (math.degrees(float(v)) for v in pose[:3])
        r = reader.read(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        rows.append((yaw, roll, None if r is None else r["tilt"], None if r is None else r["roll"]))
    det = [x for x in rows if x[2] is not None]
    if not det:
        return {"status": "error", "reason": "no faces detected"}
    yaw = np.array([x[0] for x in det])
    roll = np.array([x[1] for x in det])
    tilt = np.array([x[2] for x in det])
    mroll = np.array([x[3] for x in det])
    front = np.abs(yaw) < 15
    # AFLW2000's roll sign convention differs between toolkits: fit the sign once on near-frontal faces and say so
    sign = 1.0 if np.corrcoef(tilt[front], roll[front])[0, 1] >= 0 else -1.0
    sign_m = 1.0 if np.corrcoef(mroll[front], roll[front])[0, 1] >= 0 else -1.0
    bins = [(0, 15), (15, 30), (30, 45), (45, 90)]
    out = []
    for lo, hi in bins:
        sel = (np.abs(yaw) >= lo) & (np.abs(yaw) < hi) & (np.abs(roll) < 45)
        out.append({"absYawDeg": f"{lo}-{hi}", "n": int(sel.sum()),
                    "lensTilt": _stats(list(tilt[sel] - sign * roll[sel])),
                    "roll3d": _stats(list(mroll[sel] - sign_m * roll[sel]))})
    log(f"  AFLW2000-3D: {len(det)}/{len(rows)} faces detected")
    return {"status": "ok", "images": len(rows), "detected": len(det), "rollSignFlipped": sign < 0,
            "licence": "AFLW2000-3D: non-commercial research use only", "byYaw": out}


def disfa(cfg: Config, reader: FaceReader, log: Callable[[str], None]) -> dict:
    root = cfg.validation.datasets.disfa_dir
    if root is None:
        return _not_run("DISFA not configured (validation.datasets.disfa_dir; licensed per request)")
    root = cfg.resolve(root)
    labels = root / "ActionUnit_Labels"
    videos = root / "Videos_LeftCamera"
    if not labels.exists() or not videos.exists():
        return _not_run(f"DISFA layout not found under {root} (ActionUnit_Labels/, Videos_LeftCamera/)")
    from scipy.stats import spearmanr

    from scope.video import frames

    def au(subject: str, k: int) -> np.ndarray:
        p = labels / subject / f"{subject}_au{k}.txt"
        return np.loadtxt(p, delimiter=",")[:, 1]

    step = cfg.validation.datasets.disfa_frame_step
    rows = []
    for sdir in sorted(p for p in labels.iterdir() if p.is_dir()):
        s = sdir.name
        vids = list(videos.glob(f"*{s}*"))
        if not vids:
            continue
        a12, a1, a2 = au(s, 12), au(s, 1), au(s, 2)
        brow, smile, b_au, s_au = [], [], [], []
        for i, rgb in frames(vids[0]):
            if i % step or i >= a1.size:
                continue
            r = reader.read(rgb)
            if r is None:
                continue
            brow.append(r["brow"])
            smile.append(r["smile"])
            b_au.append(a1[i] + a2[i])
            s_au.append(a12[i])
        rb = spearmanr(brow, b_au).statistic if len(brow) > 10 else float("nan")
        rs = spearmanr(smile, s_au).statistic if len(smile) > 10 else float("nan")
        rows.append({"subject": s, "frames": len(brow), "browVsAu1Au2Rho": _r(rb, 3), "smileVsAu12Rho": _r(rs, 3)})
        log(f"  DISFA {s}: brow rho {rows[-1]['browVsAu1Au2Rho']}, smile rho {rows[-1]['smileVsAu12Rho']}")
    if not rows:
        return _not_run("no DISFA subjects with both labels and video")
    mean = lambda k: _r(float(np.nanmean([r[k] for r in rows if r[k] is not None])), 3)  # noqa: E731
    return {"status": "ok", "subjects": rows, "meanBrowRho": mean("browVsAu1Au2Rho"),
            "meanSmileRho": mean("smileVsAu12Rho"), "licence": "DISFA: research use under its licence agreement"}


# =============================================================================================== run + report
def run_validation(cfg: Config, only: list[str] | None = None, clip_ids: list[str] | None = None,
                   download: bool = False, log: Callable[[str], None] = print) -> dict:
    want = [s for s in SECTIONS if not only or s in only]
    clips = analysed_clips(cfg, clip_ids)
    report: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "clips": [_clip_name(d) for d in clips],
                    "sections": {}}
    reader = FaceReader() if {"tilt_rotation", "robustness", "aflw2000", "disfa"} & set(want) else None
    try:
        for s in want:
            log(f"[validate] {s}")
            t0 = time.time()
            try:
                if s == "pitch_synthetic":
                    r = pitch_synthetic(cfg, log)
                elif s == "pitch_agreement":
                    r = pitch_agreement(clips)
                elif s == "tilt_rotation":
                    r = tilt_rotation(clips, cfg, reader, log)
                elif s == "robustness":
                    r = robustness(clips, cfg, reader, log)
                elif s == "aflw2000":
                    r = aflw2000(cfg, reader, download, log)
                else:
                    r = disfa(cfg, reader, log)
            except Exception as e:  # noqa: BLE001 (one failing test must not hide the others)
                r = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
            r["seconds"] = round(time.time() - t0, 1)
            report["sections"][s] = r
            log(f"[validate] {s}: {r['status']}{'' if r['status'] == 'ok' else ' (' + r.get('reason', '') + ')'}")
    finally:
        if reader:
            reader.close()
    out = cfg.resolve(cfg.paths.debug) / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = markdown(report)
    (out / "report.html").write_text(to_html(md), encoding="utf-8")
    (REPO_ROOT / "docs").mkdir(exist_ok=True)
    (REPO_ROOT / "docs" / "VALIDATION.md").write_text(md, encoding="utf-8")
    return report


def _fmt(v: object, unit: str = "") -> str:
    return "–" if v is None else f"{v}{unit}"


def _table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def markdown(rep: dict) -> str:
    S = rep["sections"]
    L = ["# Validation", "",
         f"Generated by `uv run scope validate` on {rep['generated']}. Raw numbers: `debug/validation/report.json`.",
         "",
         "These tests check whether each measurement is *accurate*: does the pitch match a known pitch, does the "
         "tilt follow a known rotation, do the numbers hold when only the picture or sound quality changes. They do "
         "not and cannot check what a measurement *means*. No test here, and no published study we know of, shows "
         "that any of these cues tells whether someone is lying; the player always answers \"Inconclusive\".", ""]
    if rep["clips"]:
        L += [f"Real clips analysed: {', '.join('`' + c + '`' for c in rep['clips'])} (fixtures/REAL_CLIPS.md).", ""]

    def head(title: str, key: str) -> bool:
        r = S.get(key)
        L.extend([f"## {title}", ""])
        if r is None:
            L.extend(["Not run in this report.", ""])
            return False
        if r["status"] != "ok":
            L.extend([f"**{r['status']}**: {r.get('reason', '')}", ""])
            return False
        return True

    if head("1. Pitch on signals with a known pitch", "pitch_synthetic"):
        r = S["pitch_synthetic"]
        L += [f"{r['utterances']} synthetic utterances (voice ranges {r['rangesHz']} Hz: rise-fall, vibrato, an "
              "unvoiced fricative gap), each tracker through the pipeline's own range finding and octave clean-up. "
              f"Error = |measured − true| / true; gross = over {r['grossErrorPct']}% (octave errors). Creaky phrase "
              "ends: every other glottal cycle weaker (a subharmonic) with 3% period jitter, as in real speech. "
              "Frames within 30 ms of a voicing edge are not scored.", ""]
        skipped = {k: v for k, v in r["trackers"].items() if v != "ok"}
        if skipped:
            L += [f"Skipped: {'; '.join(skipped.values())}.", ""]
        L += [_table(["Tracker", "Condition", "Median error", "95th pct error", "Gross errors", "Voicing recall",
                      "False voicing"],
                     [[x["tracker"], x["condition"], _fmt(x["medianErrPct"], "%"), _fmt(x["p95ErrPct"], "%"),
                       _fmt(x["grossErrPct"], "%"), _fmt(x["voicingRecallPct"], "%"), _fmt(x["falseVoicingPct"], "%")]
                      for x in r["results"]]), ""]
    if head("2. Two independent pitch trackers on real interviews", "pitch_agreement"):
        r = S["pitch_agreement"]
        L += ["The primary tracker against a second one (s06b_quality) on the guest's speech. Where they agree, the "
              "pitch is very likely right; where they do not, the player's ± grows.", ""]
        L += [_table(["Clip", "Trackers", "Voiced frames", "Agree within 10%", "Gross gaps", "Median gap",
                      "Baseline", "Baseline 95% width", "Tilt scatter", "Head turned >25°"],
                     [[x["clip"], f"{x['tracker']} vs {x['crosscheck']}", str(x["jointFrames"]),
                       _fmt(x["agreePct"], "%"), _fmt(x["grossErrorPct"], "%"), _fmt(x["medianAbsDiffHz"], " Hz"),
                       _fmt(x["baselineHz"], " Hz"), _fmt(x["baselineCiWidthHz"], " Hz"),
                       _fmt(x["tiltMedianUncDeg"], "°"), _fmt(x["highYawPct"], "%")]
                      for x in r["results"]]), ""]
    if head("3. Lens tilt under known rotations (real guest frames)", "tilt_rotation"):
        r = S["tilt_rotation"]
        lt, rr = r["lensTilt"], r["roll3d"]
        L += [f"Near-frontal guest frames rotated by {r['anglesDeg']}°. The error is the difference between the "
              "change in the measured angle and the applied rotation.", "",
              _table(["Measure", "Rotations", "Mean abs error", "95th pct", "Max"],
                     [["Lens tilt (2-D, on screen)", str(lt["n"]), _fmt(lt["mae"], "°"), _fmt(lt["p95"], "°"),
                       _fmt(lt["max"], "°")],
                      ["MediaPipe 3-D roll", str(rr["n"]), _fmt(rr["mae"], "°"), _fmt(rr["p95"], "°"),
                       _fmt(rr["max"], "°")]]), "",
              _table(["Rotation", "Lens tilt mean abs error", "Max"],
                     [[f"{a}°", _fmt(s["mae"], "°"), _fmt(s["max"], "°")] for a, s in r["byAngle"].items()]), ""]
    if head("4. Picture quality: how far the numbers move", "robustness"):
        r = S["robustness"]
        L += ["The same frames, degraded. Nothing about the face changed, so every change is measurement error. "
              "Brow change is in the guest's own standard deviations (the unit close-ups show); the brow raise "
              f"detector fires at {r['browRaiseSd']} SD.", "",
              _table(["Degradation", "Lens tilt (mean / 95th)", "Brow score (mean / 95th)",
                      "Mouth motion (mean / 95th)", "Mouth motion, relative"],
                     [[x["degradation"], f"{_fmt(x['tiltDeg']['mae'], '°')} / {_fmt(x['tiltDeg']['p95'], '°')}",
                       f"{_fmt(x['browSd']['mae'], ' SD')} / {_fmt(x['browSd']['p95'], ' SD')}",
                       f"{_fmt(x['mouthPxFr']['mae'], ' px/fr')} / {_fmt(x['mouthPxFr']['p95'], ' px/fr')}",
                       _fmt(x["mouthRelPct"]["mae"], "%")] for x in r["results"]]), ""]
    if head("5. Head roll against annotations: AFLW2000-3D", "aflw2000"):
        r = S["aflw2000"]
        L += [f"{r['detected']} of {r['images']} images with a detected face. {r['licence']}. Roll sign "
              f"{'flipped to' if r['rollSignFlipped'] else 'matches'} the on-screen convention. Faces rolled more "
              "than 45° are left out.", "",
              _table(["Head turned (|yaw|)", "Images", "Lens tilt error (mean / 95th)", "3-D roll error (mean / 95th)"],
                     [[x["absYawDeg"] + "°", str(x["n"]),
                       f"{_fmt(x['lensTilt']['mae'], '°')} / {_fmt(x['lensTilt']['p95'], '°')}",
                       f"{_fmt(x['roll3d']['mae'], '°')} / {_fmt(x['roll3d']['p95'], '°')}"] for x in r["byYaw"]]), ""]
    if head("6. Brow and smile scores against human FACS coding: DISFA", "disfa"):
        r = S["disfa"]
        L += [f"Spearman correlation per subject. Mean brow vs AU1+AU2: {r['meanBrowRho']}; mean smile vs AU12: "
              f"{r['meanSmileRho']}. {r['licence']}.", "",
              _table(["Subject", "Frames", "Brow vs AU1+AU2", "Smile vs AU12"],
                     [[x["subject"], str(x["frames"]), _fmt(x["browVsAu1Au2Rho"]), _fmt(x["smileVsAu12Rho"])]
                      for x in r["subjects"]]), ""]
    L += ["## What this does not show", "",
          "- Whether any cue means anything about honesty, stress or intent. That would need labelled real-world "
          "data that does not exist for this setting.",
          "- Accuracy on faces, voices, languages, lighting and cameras unlike the clips above. More clips help; "
          "add them to fixtures/REAL_CLIPS.md and run `scope analyze` then `scope validate`.",
          "- Brow and smile scores against human coding, unless DISFA (or a similar FACS-coded set) was run.", ""]
    return "\n".join(L)


def to_html(md: str) -> str:
    """Minimal Markdown (headings, paragraphs, lists, tables) to a standalone page."""
    out, table = [], []

    def flush() -> None:
        if table:
            rows = [r.strip().strip("|").split("|") for r in table if not set(r.replace("|", "").strip()) <= {"-", " "}]
            out.append("<table>" + "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{html.escape(c.strip())}"
                       f"</{'th' if i == 0 else 'td'}>" for c in r) + "</tr>" for i, r in enumerate(rows)) + "</table>")
            table.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush()
        if line.startswith("## "):
            out.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            out.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("- "):
            out.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    flush()
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Validation</title><style>body{font:14px Inter,"
            "system-ui,sans-serif;background:#181B1F;color:#eee;margin:24px;max-width:1200px}table{border-collapse:"
            "collapse;margin:12px 0}td,th{border-top:1px solid #333;padding:4px 10px;text-align:left}h2{color:#A9D952}"
            "</style></head><body>" + "".join(out) + "</body></html>")

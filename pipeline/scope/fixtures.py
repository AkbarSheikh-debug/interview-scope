"""Fixture generator.

1. Synthetic test media (fixtures/synthetic/, regenerated, gitignored):
   - tone_150_sine.wav, tone_150_pulse.wav: 150 Hz references for the pitch test (Phase 1).
   - geometry_clip.mp4 + geometry_clip.truth.json: a drawn face pattern whose eye line rotates by
     known angles, with a 150 Hz pulse-train voice and silences at known times. Used for ingest,
     lens-tilt geometry, pause and A/V sync tests. MediaPipe will not detect it.
2. The reel fixture (fixtures/reel/, committed): a hand-written analysis.json + tracks.f32 built from
   the numbers visible in the reel, so the player can be built before the pipeline exists.
   Only phrases visible in the reel are used as words; gaps between them stay empty.
"""

from __future__ import annotations

import json
import math
import wave
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from scope import REPO_ROOT
from scope.channels import channels_for
from scope.schema import (
    Analysis,
    Audio,
    Chart,
    CloseUp,
    EventCard,
    EvidenceItem,
    FinalResult,
    Guest,
    Label,
    Metric,
    Overlay,
    PullQuote,
    QuietRule,
    Shot,
    Source,
    Span,
    Timing,
    Turn,
    WiderView,
    Word,
)
from scope.tracks import Tracks

SYNTH_DIR = REPO_ROOT / "fixtures" / "synthetic"
REEL_DIR = REPO_ROOT / "fixtures" / "reel"


# =============================================================================================
# Synthetic audio
# =============================================================================================
def tone(f0: float, dur_s: float, sr: int, kind: str = "sine", dbfs_rms: float = -20.0) -> np.ndarray:
    """A steady tone. kind="pulse" is a harmonic-rich glottal-like pulse train (more speech-like)."""
    t = np.arange(int(round(dur_s * sr))) / sr
    if kind == "sine":
        x = np.sin(2 * np.pi * f0 * t)
    elif kind == "pulse":
        # Sum of harmonics with -12 dB/octave roll-off, below Nyquist.
        x = np.zeros_like(t)
        k = 1
        while k * f0 < sr / 2 * 0.9:
            x += np.sin(2 * np.pi * k * f0 * t) / k**2
            k += 1
    else:
        raise ValueError(kind)
    rms = np.sqrt(np.mean(x**2))
    return (x / rms * 10 ** (dbfs_rms / 20)).astype(np.float32)


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(x * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


# =============================================================================================
# Synthetic geometry clip
# =============================================================================================
GEOM = {
    "width": 640, "height": 360, "fps": 30, "duration_s": 6.0, "audio_sr": 48000,
    "f0_hz": 150.0,
    "face_center": (320.0, 180.0),
    "eye_offset": (40.0, -20.0),  # right eye relative to face centre, before rotation
    # (time, angle) keyframes, linear in between. + = clockwise on screen.
    "tilt_keys": [(0.0, 0.0), (1.0, 0.0), (2.0, 24.7), (3.0, 24.7), (4.0, -7.0), (5.0, 0.0), (6.0, 0.0)],
    "silences": [(2.0, 2.6), (4.0, 4.2)],  # only the first is >= 0.25 s
}


def _tilt_at(t: float) -> float:
    keys = GEOM["tilt_keys"]
    ts = [k[0] for k in keys]
    return float(np.interp(t, ts, [k[1] for k in keys]))


def _rotate(dx: float, dy: float, deg: float) -> tuple[float, float]:
    """Rotate in image coordinates (y down): positive degrees appear clockwise on screen."""
    a = math.radians(deg)
    return dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)


def _disc(img: np.ndarray, cx: float, cy: float, rx: float, ry: float, color, yy, xx, deg: float = 0.0) -> None:
    a = math.radians(deg)
    x, y = xx - cx, yy - cy
    u = x * math.cos(a) + y * math.sin(a)
    v = -x * math.sin(a) + y * math.cos(a)
    img[(u / rx) ** 2 + (v / ry) ** 2 <= 1.0] = color


def geometry_frame(i: int) -> tuple[np.ndarray, dict]:
    w, h, fps = GEOM["width"], GEOM["height"], GEOM["fps"]
    t = i / fps
    deg = _tilt_at(t)
    img = np.full((h, w, 3), 48, np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = GEOM["face_center"]
    _disc(img, cx, cy, 95, 125, (196, 160, 136), yy, xx, deg)
    ex, ey = GEOM["eye_offset"]
    lx, ly = _rotate(-ex, ey, deg)
    rx, ry = _rotate(ex, ey, deg)
    # Distinct colours so a test can find each eye's centroid without a face detector.
    _disc(img, cx + lx, cy + ly, 9, 9, (230, 30, 30), yy, xx)
    _disc(img, cx + rx, cy + ry, 9, 9, (30, 30, 230), yy, xx)
    speaking = not any(a <= t < b for a, b in GEOM["silences"])
    open_px = 4 + 10 * abs(math.sin(2 * math.pi * 3 * t)) if speaking else 2
    mx, my = _rotate(0, 55, deg)
    _disc(img, cx + mx, cy + my, 28, open_px, (60, 20, 30), yy, xx, deg)
    truth = {
        "frame": i, "t": round(t, 6), "lens_tilt_deg": round(deg, 6),
        "eye_l": [cx + lx, cy + ly], "eye_r": [cx + rx, cy + ry], "speaking": speaking,
    }
    return img, truth


def geometry_audio() -> np.ndarray:
    sr, dur = GEOM["audio_sr"], GEOM["duration_s"]
    x = tone(GEOM["f0_hz"], dur, sr, "pulse", dbfs_rms=-20.0)
    t = np.arange(x.size) / sr
    for a, b in GEOM["silences"]:
        x[(t >= a) & (t < b)] = 0.0
    rng = np.random.default_rng(3)
    x += (rng.standard_normal(x.size) * 10 ** (-70 / 20)).astype(np.float32)  # -70 dBFS floor
    return x.astype(np.float32)


def _open_video_stream(container: av.container.OutputContainer, fps: int, w: int, h: int):
    for codec in ("libx264", "libopenh264", "h264_mf", "h264", "mpeg4"):
        try:
            s = container.add_stream(codec, rate=Fraction(fps, 1))
        except Exception:
            continue
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt = w, h, "yuv420p"
        if codec == "libx264":
            cc.options = {"crf": "12", "g": "15", "bf": "0"}
        return s
    raise RuntimeError("PyAV has no H.264 or MPEG-4 encoder available")


def write_geometry_clip(path: Path) -> dict:
    """Write the synthetic clip and return its ground truth."""
    w, h, fps, dur = GEOM["width"], GEOM["height"], GEOM["fps"], GEOM["duration_s"]
    n = int(round(dur * fps))
    path.parent.mkdir(parents=True, exist_ok=True)
    frames_truth = []
    with av.open(str(path), "w") as c:
        vs = _open_video_stream(c, fps, w, h)
        aus = c.add_stream("aac", rate=GEOM["audio_sr"])
        aus.codec_context.layout = "mono"
        for i in range(n):
            img, tr = geometry_frame(i)
            frames_truth.append(tr)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = i
            vf.time_base = Fraction(1, fps)
            for p in vs.encode(vf):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        audio = geometry_audio()
        hop = 1024
        for k in range(0, audio.size, hop):
            chunk = audio[k : k + hop]
            af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate = GEOM["audio_sr"]
            af.pts = k
            af.time_base = Fraction(1, GEOM["audio_sr"])
            for p in aus.encode(af):
                c.mux(p)
        for p in aus.encode():
            c.mux(p)
    return {
        "width": w, "height": h, "fps": fps, "num_frames": n, "duration_s": dur,
        "video_codec": vs.codec_context.name,
        "f0_hz": GEOM["f0_hz"],
        "silences": GEOM["silences"],
        "quiet_intervals_expected": [list(s) for s in GEOM["silences"] if s[1] - s[0] >= 0.25],
        "tilt_convention": "atan2(yR - yL, xR - xL) in image coords; + = clockwise on screen",
        "frames": frames_truth,
    }


# =============================================================================================
# Speech clip (Windows text-to-speech): interviewer (Zira) asks, guest (David) answers
# =============================================================================================
SPEECH = {
    "question": "Should AI companies merge?",
    "answer_ssml": (
        "Look, I mean, <break time='300ms'/> you could have government oversight of the technology."
        "<break time='900ms'/> You could, you could, you could merge. <break time='900ms'/>"
        " Maybe, one of twenty."
    ),
    "lead_s": 0.4, "gap_s": 0.7, "tail_s": 0.6, "sr": 16000,
}

_TTS_PS1 = r"""
param([string]$Voice, [string]$Ssml, [string]$Out)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice($Voice)
$bits = [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen
$mono = [System.Speech.AudioFormat.AudioChannel]::Mono
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, $bits, $mono)
$s.SetOutputToWaveFile($Out, $fmt)
$doc = "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>" + $Ssml + "</speak>"
$s.SpeakSsml($doc)
$s.Dispose()
"""


def _tts(voice: str, ssml: str, out: Path) -> np.ndarray:
    import shutil
    import subprocess
    import tempfile

    ps = shutil.which("pwsh") or shutil.which("powershell")
    if ps is None:
        raise RuntimeError("PowerShell not found (the speech fixture needs Windows text-to-speech)")
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "tts.ps1"
        script.write_text(_TTS_PS1, encoding="utf-8")
        subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                        "-Voice", voice, "-Ssml", ssml, "-Out", str(out)], check=True, capture_output=True)
    with wave.open(str(out), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    return pcm.astype(np.float32) / 32768


def _onset(x: np.ndarray, sr: int, threshold_db: float = -45.0) -> int:
    """First sample of the first 10 ms block above threshold."""
    n = sr // 100
    blocks = x[: x.size // n * n].reshape(-1, n)
    db = 10 * np.log10(np.mean(blocks.astype(np.float64) ** 2, axis=1) + 1e-20)
    above = np.flatnonzero(db > threshold_db)
    return int(above[0] * n) if above.size else 0


def make_speech_clip(out_dir: Path = SYNTH_DIR) -> list[Path]:
    """speech_clip.mp4 + truth: question (Zira), gap, answer (David). Windows only."""
    sp, sr = SPEECH, SPEECH["sr"]
    out_dir.mkdir(parents=True, exist_ok=True)
    q = _tts("Microsoft Zira Desktop", SPEECH["question"], out_dir / "speech_question.wav")
    a = _tts("Microsoft David Desktop", SPEECH["answer_ssml"], out_dir / "speech_answer.wav")
    a = a[_onset(a, sr):]  # trim TTS lead-in so the answer onset is exact
    q = q[_onset(q, sr):]
    def gap(key: str) -> np.ndarray:
        return np.zeros(int(sp[key] * sr))

    parts = [gap("lead_s"), q, gap("gap_s"), a, gap("tail_s")]
    x = np.concatenate(parts).astype(np.float32)
    q_start = sp["lead_s"]
    a_start = (int(sp["lead_s"] * sr) + q.size + int(sp["gap_s"] * sr)) / sr
    wav = out_dir / "speech_clip.wav"
    write_wav(wav, x, sr)
    fps = GEOM["fps"]
    n_frames = int(math.floor(x.size / sr * fps))
    clip = out_dir / "speech_clip.mp4"
    _write_clip(clip, n_frames, fps, lambda i: geometry_frame(i % (GEOM["fps"] * int(GEOM["duration_s"])))[0],
                _resample_48k(x, sr), 48000)
    truth = {
        "question": {"speaker": "interviewer", "voice": "Zira", "startS": q_start, "endS": q_start + q.size / sr},
        "answer": {"speaker": "guest", "voice": "David", "startS": a_start, "endS": a_start + a.size / sr},
        "durationS": x.size / sr,
        "note": "Answer onset is exact (TTS lead-in trimmed). Words are the reel's phrases, spoken by TTS.",
    }
    tp = out_dir / "speech_clip.truth.json"
    tp.write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return [wav, clip, tp]


def _resample_48k(x: np.ndarray, sr: int) -> np.ndarray:
    from scipy.signal import resample_poly

    return resample_poly(x, 48000 // math.gcd(48000, sr), sr // math.gcd(48000, sr)).astype(np.float32)


def _write_clip(path: Path, n_frames: int, fps: int, frame_fn, audio: np.ndarray, audio_sr: int) -> str:
    """H.264 + AAC mp4 from a frame function and a mono float32 track. Returns the video codec used."""
    first = frame_fn(0)
    h, w = first.shape[:2]
    with av.open(str(path), "w") as c:
        vs = _open_video_stream(c, fps, w, h)
        aus = c.add_stream("aac", rate=audio_sr)
        aus.codec_context.layout = "mono"
        for i in range(n_frames):
            vf = av.VideoFrame.from_ndarray(frame_fn(i) if i else first, format="rgb24")
            vf.pts = i
            vf.time_base = Fraction(1, fps)
            for p in vs.encode(vf):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        for k in range(0, audio.size, 1024):
            af = av.AudioFrame.from_ndarray(audio[k : k + 1024].reshape(1, -1).astype(np.float32),
                                            format="fltp", layout="mono")
            af.sample_rate = audio_sr
            af.pts = k
            af.time_base = Fraction(1, audio_sr)
            for p in aus.encode(af):
                c.mux(p)
        for p in aus.encode():
            c.mux(p)
        return vs.codec_context.name


def make_synthetic(out_dir: Path = SYNTH_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 16000
    paths = []
    for kind in ("sine", "pulse"):
        p = out_dir / f"tone_150_{kind}.wav"
        write_wav(p, tone(150.0, 3.0, sr, kind), sr)
        paths.append(p)
    clip = out_dir / "geometry_clip.mp4"
    truth = write_geometry_clip(clip)
    truth_path = out_dir / "geometry_clip.truth.json"
    truth_path.write_text(json.dumps(truth, indent=1), encoding="utf-8")
    return [*paths, clip, truth_path]


# =============================================================================================
# Reel fixture
# =============================================================================================
REEL = {
    "duration_s": 46.96, "fps": 30, "width": 1920, "height": 1080,
    "question": "Should AI companies merge?", "pronoun": "he",
    "baseline_hz": 119.0, "guest": "SPEAKER_01",
    "quiet": [(2.85, 3.20), (9.30, 9.62), (18.90, 19.25), (26.40, 26.80), (35.10, 35.50), (43.90, 44.30)],
    "guest_until": 44.30,  # then a CUTAWAY wide shot to the end
}

# Only phrases visible in the reel. (text, start, end, syllables, extra fields)
_REEL_WORDS: list[tuple[str, float, float, int, dict]] = [
    ("Look,", 0.04, 0.30, 1, {"peak_f0_hz": 221.0}),
    ("I", 0.36, 0.48, 1, {"is_hedge": True}),
    ("mean,", 0.50, 0.80, 1, {"is_hedge": True}),
    ("you", 3.30, 3.48, 1, {}), ("could", 3.48, 3.70, 1, {}), ("have", 3.70, 3.90, 1, {}),
    ("government", 3.92, 4.45, 3, {"peak_f0_hz": 147.0}), ("oversight", 4.47, 4.95, 3, {}),
    ("of", 4.97, 5.05, 1, {}), ("the", 5.05, 5.15, 1, {}), ("technology.", 5.15, 5.80, 4, {}),
    ("You", 9.67, 9.85, 1, {}), ("could,", 9.85, 10.10, 1, {}),
    ("you", 10.15, 10.30, 1, {}), ("could,", 10.30, 10.55, 1, {}),
    ("you", 10.60, 10.75, 1, {}), ("could", 10.75, 11.00, 1, {}),
    ("You", 19.30, 19.45, 1, {}), ("could", 19.45, 19.70, 1, {}), ("merge", 19.70, 20.10, 1, {"peak_f0_hz": 152.0}),
    ("One", 27.00, 27.20, 1, {}), ("approach", 27.20, 27.65, 2, {}), ("you", 27.65, 27.80, 1, {}),
    ("should", 27.80, 28.00, 1, {}), ("consider.", 28.00, 28.60, 3, {}),
    ("somewhat", 36.40, 36.85, 2, {}), ("crazy", 36.85, 37.30, 2, {}),
    ("Maybe…", 40.67, 41.00, 2, {"is_hedge": True}), ("one", 41.30, 41.45, 1, {}),
    ("of", 41.45, 41.55, 1, {}), ("twenty…", 41.55, 41.95, 2, {}),
]


def _bump(t: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((t - center) / sigma) ** 2)


def _set_peak(x: np.ndarray, t: np.ndarray, center: float, target: float, sigma: float) -> None:
    """Add a gaussian bump so that x at the sample nearest `center` equals `target`."""
    k = int(np.argmin(np.abs(t - center)))
    x += (target - x[k]) * _bump(t, t[k], sigma)


def _seq_sum(values: list[float]) -> float:
    s = 0.0
    for v in values:
        s += v
    return s


def build_reel_fixture() -> tuple[Analysis, Tracks]:
    rng = np.random.default_rng(7)
    dur, fps = REEL["duration_s"], REEL["fps"]
    n_fr = int(math.floor(dur * fps + 0.5))
    n_au = int(round(dur / 0.01))
    ta = np.arange(n_au) * 0.01
    tv = np.arange(n_fr) / fps
    quiet = REEL["quiet"]
    in_quiet_a = np.zeros(n_au, bool)
    for a, b in quiet:
        in_quiet_a |= (ta >= a) & (ta < b)
    guest_a = ta < REEL["guest_until"]

    # ---- audio (100 Hz) -------------------------------------------------------------------
    base = REEL["baseline_hz"]
    f0 = base * (1 + 0.10 * np.sin(2 * np.pi * ta / 1.7) + 0.04 * np.sin(2 * np.pi * ta / 0.43))
    for center, target in ((0.12, 221.0), (118 / fps, 147.0), (19.90, 152.0)):
        _set_peak(f0, ta, center, target, 0.09)
    voiced = guest_a & ~in_quiet_a & (np.sin(2 * np.pi * ta / 0.37 + 1.0) > -0.55)
    for center in (0.12, 118 / fps, 19.90):  # keep the peaks voiced
        voiced |= np.abs(ta - center) < 0.12
    level = -24 + 3 * np.sin(2 * np.pi * ta / 2.3) + rng.normal(0, 0.6, n_au)
    _set_peak(level, ta, 118 / fps, -21.0, 0.05)
    level[in_quiet_a] = -52 + rng.normal(0, 1.0, int(in_quiet_a.sum()))
    level[~guest_a] = -30 + rng.normal(0, 1.0, int((~guest_a).sum()))
    rate = np.where(guest_a & ~in_quiet_a, 4.6 + 0.8 * np.sin(2 * np.pi * ta / 3.1), 0.0)
    audio = Audio(
        quiet_rule=QuietRule(below_dbfs=-40.0, min_s=0.25),
        f0_hz=[round(float(v), 2) if ok else None for v, ok in zip(f0, voiced, strict=True)],
        level_dbfs=[round(float(v), 2) for v in level],
        syllable_rate=[round(float(v), 3) for v in rate],
    )

    # ---- tracks (per video frame) ---------------------------------------------------------
    tracks = Tracks.empty(channels_for("fast"), n_fr)
    face_vis = tv < REEL["guest_until"]
    quiet_v = np.zeros(n_fr, bool)
    for a, b in quiet:
        quiet_v |= (tv >= a) & (tv < b)

    tilt = -1.0 + 1.5 * np.sin(2 * np.pi * tv / 7.0) + rng.normal(0, 0.25, n_fr)
    _set_peak(tilt, tv, 118 / fps, -1.0, 0.3)
    _set_peak(tilt, tv, 194 / fps, 9.0, 0.35)
    _set_peak(tilt, tv, 13.0, -7.0, 0.4)
    _set_peak(tilt, tv, 1090 / fps, 24.7, 0.45)

    fx = 820 + 12 * np.sin(2 * np.pi * tv / 11.0)
    fy = 260 + 6 * np.sin(2 * np.pi * tv / 8.0)
    fw = np.full(n_fr, 330.0)
    fh = np.full(n_fr, 430.0)
    cx, cy = fx + fw / 2, fy + fh * 0.42
    iod = 0.42 * fw
    a = np.radians(tilt)
    eye_lx, eye_ly = cx - iod / 2 * np.cos(a), cy - iod / 2 * np.sin(a)
    eye_rx, eye_ry = cx + iod / 2 * np.cos(a), cy + iod / 2 * np.sin(a)
    mouth_d = 0.62 * fw  # eye-line centre to mouth centre, rotated with the head
    mcx, mcy = cx - mouth_d * np.sin(a), cy + mouth_d * np.cos(a)

    mouth = np.where(quiet_v, 0.05, 0.6 + 0.7 * np.abs(np.sin(2 * np.pi * tv / 0.9)))
    _set_peak(mouth, tv, 118 / fps, 1.3, 0.04)
    _set_peak(mouth, tv, 40.77, 4.2, 0.12)
    brow = 0.1 * rng.standard_normal(n_fr)
    _set_peak(brow, tv, 0.15, 3.2, 0.08)
    smile = 0.12 + 0.03 * rng.standard_normal(n_fr)
    _set_peak(smile, tv, 40.77, 0.82, 0.2)
    palms = np.where((tv >= 40.60) & (tv <= 41.10), 0.9, 0.02)

    vals = {
        "face_x": fx, "face_y": fy, "face_w": fw, "face_h": fh, "iod_px": iod,
        "eye_l_x": eye_lx, "eye_l_y": eye_ly, "eye_r_x": eye_rx, "eye_r_y": eye_ry,
        "mouth_cx": mcx, "mouth_cy": mcy,
        "head_yaw_deg": 4 * np.sin(2 * np.pi * tv / 9.0),
        "head_pitch_deg": -3 + 2 * np.sin(2 * np.pi * tv / 6.0),
        "head_roll_deg": 0.92 * tilt,
        "lens_tilt_deg": tilt,
        "mouth_flow_px_fr": mouth,
        "mouth_flow_iod_s": mouth * fps / iod,
        "brow_raise": brow, "smile": smile, "palms_open_score": palms,
        "landmark_conf": np.full(n_fr, 0.95),
        "disp_tilt_deg": tilt,
        "disp_mouth_px_fr": mouth,
    }
    for name, v in vals.items():
        tracks[name] = np.where(face_vis, v, np.nan)
    f0_frames = np.interp(tv, ta, np.where(voiced, f0, np.nan))
    _set_peak(f0_frames, tv, 118 / fps, 147.0, 0.05)  # the reel's readout at 00:03.92: 147 Hz, +24%
    tracks["disp_pitch_hz"] = f0_frames
    tracks["disp_pitch_pct"] = (f0_frames / base - 1) * 100
    # transparency "+-" channels (layout only; the reel shows none of them)
    tracks["disp_pitch_unc_hz"] = np.where(np.isfinite(f0_frames), 1.5 + np.abs(np.sin(2 * np.pi * tv / 7.0)), np.nan)
    tracks["disp_tilt_unc_deg"] = np.where(face_vis, 0.3 + 0.2 * np.abs(np.sin(2 * np.pi * tv / 5.0)), np.nan)
    tracks["disp_mouth_unc_px_fr"] = np.where(face_vis, 0.1 + 0.1 * np.abs(np.sin(2 * np.pi * tv / 3.0)), np.nan)

    def at(name: str, t: float) -> float:
        return float(tracks[name][int(round(t * fps))])

    # ---- evidence -------------------------------------------------------------------------
    ev = [
        EvidenceItem(id="ev_01", cue_kind="pitch_peak", region="face", at_s=0.12, start_s=0.04, end_s=0.30,
                     score=0.95, metrics={"peakF0Hz": 221, "word": "Look", "baselineHz": 119}),
        EvidenceItem(id="ev_02", cue_kind="brow_raise", region="forehead", at_s=0.15, start_s=0.05, end_s=0.35,
                     score=0.9, metrics={"browRaiseSd": 3.2}),
        EvidenceItem(id="ev_03", cue_kind="head_tilt", region="eyes", at_s=6.48, start_s=6.1, end_s=6.9,
                     score=0.6, metrics={"tiltDeg": 9}),
        EvidenceItem(id="ev_04", cue_kind="repetition", region="mouth", at_s=9.67, start_s=9.67, end_s=11.0,
                     score=0.85, metrics={"phrase": "you could", "count": 3}),
        EvidenceItem(id="ev_05", cue_kind="pitch_peak", region="face", at_s=19.9, start_s=19.7, end_s=20.1,
                     score=0.55, metrics={"peakF0Hz": 152, "word": "merge", "baselineHz": 119}),
        EvidenceItem(id="ev_06", cue_kind="head_tilt", region="eyes", at_s=36.33, start_s=35.9, end_s=36.8,
                     score=0.9, metrics={"tiltDeg": 24.7}),
        EvidenceItem(id="ev_07", cue_kind="hedge", region="mouth", at_s=40.67, start_s=40.67, end_s=41.0,
                     score=0.6, metrics={"word": "Maybe"}),
        EvidenceItem(id="ev_08", cue_kind="smile", region="mouth", at_s=40.77, start_s=40.6, end_s=41.0,
                     score=0.82, metrics={"smileScore": 0.82}),
        EvidenceItem(id="ev_09", cue_kind="open_hands", region="upper_body", at_s=40.8, start_s=40.6, end_s=41.1,
                     score=0.9, metrics={"palmsOpenScore": 0.9}),
    ]

    events = [
        EventCard(category="OPENING_WORDS", at_s=0.0, title="Opening words",
                  body="The answer opens with \"Look, I mean\".", evidence_ids=["ev_01"]),
        EventCard(category="TOPIC", at_s=3.30, title="The answer turns to oversight",
                  body="He brings up government oversight of the technology.", evidence_ids=[]),
        EventCard(category="FACIAL_MOVEMENT", at_s=6.48, title="A brief head tilt",
                  body="The head tilts about 9° to one side.", evidence_ids=["ev_03"]),
        EventCard(category="REPETITION", at_s=9.67, title="Repeated words",
                  body="\"You could\" is said three times in a row.", evidence_ids=["ev_04"]),
        EventCard(category="WORD_CHOICE", at_s=19.30, title="\"You could merge\"",
                  body="A merger is framed as an option, not a plan.", evidence_ids=["ev_05"]),
        EventCard(category="QUALIFICATION", at_s=22.12, title="A qualification",
                  body="The point is followed by a qualifying clause.", evidence_ids=[]),
        EventCard(category="FACIAL_MOVEMENT", at_s=35.58, title="Head tilt",
                  body="The head tilts to one side before \"somewhat crazy\".", evidence_ids=["ev_06"]),
        EventCard(category="WORD_CHOICE", at_s=39.00, title="Maybe… one of twenty",
                  body="The estimate is hedged with \"Maybe\".", evidence_ids=["ev_07"]),
        EventCard(category="CLOSING_POSITION", at_s=42.50, title="The choice remains open",
                  body="He ends without endorsing a merger.", evidence_ids=[]),
    ]

    def crop(cx_: float, cy_: float, zoom: float) -> tuple[float, float, float, float]:
        h = REEL["height"] / zoom
        w = h * REEL["width"] / REEL["height"]
        return (round(cx_ - w / 2, 1), round(cy_ - h / 2, 1), round(w, 1), round(h, 1))

    def pt(x: float, y: float) -> tuple[float, float]:
        return (round(x, 1), round(y, 1))

    # Close-up 01: creases above the brow (fallback offsets 0.35 / 0.55 eye-widths).
    t1 = 0.25
    l1 = (at("eye_l_x", t1), at("eye_l_y", t1))
    r1 = (at("eye_r_x", t1), at("eye_r_y", t1))
    iod1 = at("iod_px", t1)
    creases = []
    for off in (0.35, 0.55):
        line = []
        for s in np.linspace(-0.2, 1.2, 9):
            x = l1[0] + (r1[0] - l1[0]) * s
            y = l1[1] + (r1[1] - l1[1]) * s - iod1 * (0.45 + off) + 6 * math.sin(math.pi * s)
            line.append(pt(x, y))
        creases.append(line)
    mid1 = ((l1[0] + r1[0]) / 2, (l1[1] + r1[1]) / 2 - iod1 * 0.7)

    # Close-up 04: line through both lens centres.
    t4 = 36.33
    l4 = pt(at("eye_l_x", t4), at("eye_l_y", t4))
    r4 = pt(at("eye_r_x", t4), at("eye_r_y", t4))
    # Close-up 05: outer lip contour.
    t5 = 40.87
    m5 = (at("mouth_cx", t5), at("mouth_cy", t5))
    iod5 = at("iod_px", t5)
    lip = [pt(m5[0] + 0.55 * iod5 * math.cos(th), m5[1] + 0.22 * iod5 * math.sin(th))
           for th in np.linspace(0, 2 * math.pi, 25)]

    close_ups = [
        CloseUp(index=1, at_s=0.04, freeze_s=0.25, slow_rate=0.125, region="forehead",
                crop_box=crop(mid1[0], mid1[1] + 40, 5.5),
                overlay=Overlay(kind="creases", polylines=creases,
                                labels=[Label(text="CREASES", at=pt(creases[1][-1][0] + 12, creases[1][-1][1]))]),
                caption="Forehead contours", title="Raised eyebrows", quote="Look, I mean",
                observation="The eyebrows lift and two forehead lines appear on the first word.",
                possible_meaning="Raised brows may add emphasis to an opening word.",
                metric=Metric(value="221 Hz", label="Peak pitch on 'Look'"),
                chart=Chart(kind="audioLevel", window_s=(0.0, 1.5)), hold_s=5.0, evidence_ids=["ev_01", "ev_02"]),
        CloseUp(index=2, at_s=9.67, freeze_s=10.30, slow_rate=0.5, region="face",
                crop_box=crop(at("face_x", 10.3) + 165, at("face_y", 10.3) + 200, 3.5),
                overlay=Overlay(kind="none", polylines=[], labels=[]),
                caption="Phrase repetition", title="Repeated words", quote="You could, you could, you could",
                observation="The same two words are said three times in a row.",
                possible_meaning="Repeating an opening phrase can buy time to plan the next words.",
                metric=Metric(value="3×", label="\"You could\""),
                chart=Chart(kind="audioLevel", window_s=(9.0, 11.5)), hold_s=5.0, evidence_ids=["ev_04"]),
        # 03 was not captured in the recordings: placeholder built from the "You could merge" pitch rise.
        CloseUp(index=3, at_s=19.70, freeze_s=19.90, slow_rate=0.5, region="face",
                crop_box=crop(at("face_x", 19.9) + 165, at("face_y", 19.9) + 200, 3.2),
                overlay=Overlay(kind="none", polylines=[], labels=[]),
                caption="Pitch on one word", title="Rising pitch", quote="You could merge",
                observation="Pitch rises to 152 Hz on \"merge\".",
                possible_meaning="A pitch rise can draw attention to the key word.",
                metric=Metric(value="152 Hz", label="Peak pitch on 'merge'"),
                chart=Chart(kind="audioLevel", window_s=(18.8, 21.0)), hold_s=5.0, evidence_ids=["ev_05"]),
        CloseUp(index=4, at_s=36.33, freeze_s=36.33, slow_rate=0.5, region="eyes",
                crop_box=crop((l4[0] + r4[0]) / 2, (l4[1] + r4[1]) / 2, 3.4),
                overlay=Overlay(kind="lensLine", polylines=[[l4, r4]],
                                labels=[Label(text="24.7°", at=pt(r4[0] + 20, r4[1]))]),
                caption="Line between lenses", title="Head tilt", quote="somewhat crazy",
                observation="The head tilts clockwise just before \"somewhat crazy\".",
                possible_meaning="A head tilt may soften the words that follow.",
                metric=Metric(value="24.7°", label="Tilt of the glasses"),
                chart=Chart(kind="lensTilt", window_s=(34.5, 38.0)), hold_s=5.0, evidence_ids=["ev_06"]),
        CloseUp(index=5, at_s=40.67, freeze_s=40.87, slow_rate=0.25, region="mouth",
                crop_box=crop(m5[0], m5[1], 6.1),
                overlay=Overlay(kind="lipContour", polylines=[lip],
                                labels=[Label(text="CORNER", at=lip[0]), Label(text="LOWER LIP", at=lip[6])]),
                caption="Outer lip contours", title="A smile and open hands", quote="Maybe… one of twenty",
                observation="The mouth widens into a smile and both palms turn open.",
                possible_meaning="A smile with open hands may soften the estimate.",
                metric=Metric(value="0.82", label="Smile score"),
                chart=Chart(kind="mouthMotion", window_s=(39.5, 42.0)),
                wider_view=WiderView(at_s=40.8, label="Both palms open"),
                hold_s=5.0, evidence_ids=["ev_07", "ev_08", "ev_09"]),
    ]

    words = [Word(text=tx, start_s=s, end_s=e, speaker_id=REEL["guest"], syllables=syl, **extra)
             for tx, s, e, syl, extra in _REEL_WORDS]

    analysis = Analysis(
        source=Source(file="reel_source.mp4", duration_s=dur, fps=fps, width=REEL["width"], height=REEL["height"]),
        question=REEL["question"],
        guest=Guest(speaker_id=REEL["guest"], face_track_id=0, pitch_baseline_hz=base, pronoun=REEL["pronoun"]),
        tracks_meta=tracks.meta(),
        words=words,
        turns=[Turn(speaker_id=REEL["guest"], start_s=0.0, end_s=REEL["guest_until"])],
        quiet_intervals=[Span(start_s=a, end_s=b) for a, b in quiet],
        shots=[Shot(kind="guest", start_s=0.0, end_s=REEL["guest_until"]),
               Shot(kind="cutaway", start_s=REEL["guest_until"], end_s=dur)],
        audio=audio,
        evidence=ev,
        events=events,
        close_ups=close_ups,
        final=FinalResult(
            stance_question="Does he support a merger?",
            stance_answer="No clear endorsement",
            stance_summary="He describes a merger as one possible approach but does not back it.",
            pull_quote=PullQuote(text="One approach you should consider.", at_s=27.0),
        ),
        timing=Timing(resume_ramp_s=0.4, overlay_draw_s=0.4, crossfade_s=0.3, final_screen_s=6.0),
    )
    return analysis, tracks


SAMPLE_FRAMES = (0, 118, 194, 1090, 1223, 1340, 1408)


def tracks_expected(tracks: Tracks) -> dict:
    """Checksums the TypeScript test compares against (exact float32 values, sequential sums)."""
    out = {"numChannels": len(tracks.names), "numFrames": tracks.num_frames, "channels": {}}
    for name in tracks.names:
        col = tracks[name]
        finite = [float(v) for v in col.tolist() if not math.isnan(v)]
        out["channels"][name] = {
            "nanCount": int(np.isnan(col).sum()),
            "finiteSum": _seq_sum(finite),
            "samples": {str(f): (None if math.isnan(col[f]) else float(col[f])) for f in SAMPLE_FRAMES},
        }
    return out


def make_reel(out_dir: Path = REEL_DIR) -> list[Path]:
    analysis, tracks = build_reel_fixture()
    out_dir.mkdir(parents=True, exist_ok=True)
    a_path, t_path, e_path = out_dir / "analysis.json", out_dir / "tracks.f32", out_dir / "tracks.expected.json"
    analysis.write(a_path)
    tracks.write(t_path)
    e_path.write_text(json.dumps(tracks_expected(tracks), indent=1) + "\n", encoding="utf-8")
    return [a_path, t_path, e_path]


# =============================================================================================
# Real clips (fixtures/REAL_CLIPS.md): freely licensed public interviews, downloaded on demand
# =============================================================================================
REAL_DIR = REPO_ROOT / "fixtures" / "real"
REAL_CLIPS = {
    "voa_rudiger_part2.webm": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/b/bc/"
               "VOA_Interview%2C_Part_2-_Chelsea_Football_Star_Antonio_Rudiger.webm",
        "sha256": "28965772b6af2cb6fa89a7b4bd230811e880b2cecb4ada7ca4b9514ad6b182d4",
        "licence": "Public domain (Voice of America)",
    },
    # validation clips (scope validate): different speakers, voices, studios and editing
    "nasa_ott_earthday2023.webm": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/b/b3/NASA_Interview_Opportunity-_Celebrate_our_"
               "Dynamic_Planet_with_a_NASA_Expert_this_Earth_Day_%28SVS14327_-_Lesley_Ott_2023EarthDay_Interview%29.webm",
        "sha256": "7c544483a84c92120d5be28c451971308ef7699f2f06e58f528bacaa01fe543b",
        "licence": "Public domain (NASA Scientific Visualization Studio)",
    },
    "voa_gates_moment_of_lift.webm": {
        "url": "https://upload.wikimedia.org/wikipedia/commons/6/60/The_Moment_of_Lift_with_Melinda_Gates.webm",
        "sha256": "a88fc59907dec26b2f8823cf98fcc76bca515cb88b8d3b483b67c2f2309ba2da",
        "licence": "Public domain (Voice of America)",
    },
}


def fetch_real_clips(out_dir: Path = REAL_DIR) -> list[Path]:
    import hashlib
    import shutil
    import urllib.request

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, info in REAL_CLIPS.items():
        p = out_dir / name
        if not p.exists():
            req = urllib.request.Request(info["url"], headers={"User-Agent": "InterviewScope-test/0.1"})
            tmp = p.with_suffix(p.suffix + ".part")
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(p)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != info["sha256"]:
            raise RuntimeError(f"{name}: checksum mismatch ({h}); delete it and fetch again")
        paths.append(p)
    paths.append(make_cutaway_clip(out_dir / "voa_rudiger_part2.webm", out_dir))
    return paths


# Derived from the VOA clip for the full-profile guest lock (Phase 7 "Done when"): guest close-ups (a tighter crop,
# so a different face scale), interviewer cutaways and wide split-screen shots, audio continuous. Source seconds
# 0-40: the guest answers until 32.0 s (also over the first cutaway), the interviewer asks 32.3-38.5 s.
CUTAWAY_CLIP = "voa_cutaways.mp4"
CUTAWAY_SEGMENTS = [(0.0, 8.0, "guest"), (8.0, 14.0, "cutaway"), (14.0, 22.0, "wide"), (22.0, 28.0, "guest"),
                    (28.0, 34.0, "cutaway"), (34.0, 40.0, "wide")]
_CUTAWAY_VIEW = {
    "guest": "crop=600:675:1260:100,scale=640:720,pad=1280:720:320:0",   # the guest's half, tight
    "cutaway": "crop=960:1080:0:0,scale=640:720,pad=1280:720:320:0",     # the interviewer's half
    "wide": "scale=1280:720",                                            # both
}


def make_cutaway_clip(src: Path | None = None, out_dir: Path = REAL_DIR) -> Path:
    import subprocess

    from scope.media import find_ffmpeg

    src = src or REAL_DIR / "voa_rudiger_part2.webm"
    out = out_dir / CUTAWAY_CLIP
    if out.exists():
        return out
    ff = find_ffmpeg()
    if ff is None:
        raise RuntimeError("ffmpeg not found")
    n = len(CUTAWAY_SEGMENTS)
    parts = [f"[0:v]split={n}" + "".join(f"[s{k}]" for k in range(n))]
    for k, (a, b, view) in enumerate(CUTAWAY_SEGMENTS):
        parts.append(f"[s{k}]trim={a}:{b},setpts=PTS-STARTPTS,{_CUTAWAY_VIEW[view]},setsar=1[v{k}]")
    parts.append("".join(f"[v{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0[v]")
    end = CUTAWAY_SEGMENTS[-1][1]
    parts.append(f"[0:a]atrim=0:{end},asetpts=PTS-STARTPTS[a]")
    tmp = out.with_suffix(".part.mp4")
    subprocess.run([ff.path, "-y", "-v", "error", "-i", str(src), "-filter_complex", ";".join(parts),
                    "-map", "[v]", "-map", "[a]", "-r", "25", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", str(tmp)], check=True)
    tmp.replace(out)
    return out

"""s01 ingest: working copy at the source frame rate + 16 kHz mono WAV aligned to the first video frame.

Keep the source's own frame rate. A constant-frame-rate H.264 (yuv420p) source is
remuxed (stream copy, +faststart); otherwise it is encoded once at CRF `media.working_crf` with GOP
`media.working_gop` and CFR timing (no interpolation). The working copy is the one frame index used by
measurement, tracks.f32 and playback. The original file is kept untouched for freeze-frame stills.

Outputs: working.mp4, audio16k.wav, ingest.json
"""

from __future__ import annotations

import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import soundfile as sf

from scope.job import Job, Stage
from scope.media import Tool, find_ffmpeg

BROWSER_AUDIO = {"aac", "mp3"}


STANDARD_RATES = (Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
                  Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60), Fraction(120))


def nominal_rate(pts: list[float], fallback: Fraction) -> Fraction:
    """Frame rate from the median frame interval, snapped to a standard rate within 0.5%.

    The container's average rate is wrong for variable-frame-rate sources (dropped frames pull it down).
    """
    if len(pts) < 3:
        return fallback
    fps = 1.0 / float(np.median(np.diff(np.asarray(pts))))
    best = min(STANDARD_RATES, key=lambda r: abs(float(r) - fps))
    if abs(float(best) - fps) / fps <= 0.005:
        return best
    return Fraction(fps).limit_denominator(1001)


def packet_times(path: Path) -> tuple[list[float], Fraction]:
    """Presentation times (s) of every video packet, sorted, without decoding, and the nominal rate."""
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        tb = v.time_base
        pts = sorted(float(p.pts * tb) for p in c.demux(v) if p.pts is not None and p.size > 0)
        fallback = Fraction(v.average_rate or v.base_rate or 0)
    return pts, nominal_rate(pts, fallback)


def is_constant_frame_rate(pts: list[float], fps: float, tolerance: float = 0.25) -> bool:
    """True when every frame interval is within `tolerance` of one nominal frame duration."""
    if len(pts) < 3 or fps <= 0:
        return False
    d = np.diff(np.asarray(pts))
    nominal = 1.0 / fps
    return bool(np.all(np.abs(d - nominal) <= tolerance * nominal))


def stream_start(path: Path, kind: str) -> float:
    with av.open(str(path)) as c:
        streams = c.streams.video if kind == "video" else c.streams.audio
        s = streams[0]
        if s.start_time is None:
            return 0.0
        return float(s.start_time * s.time_base)


def _ffmpeg(ff: Tool, args: list[str]) -> None:
    cmd = [ff.path, "-hide_banner", "-loglevel", "error", "-y", *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(args)}\n{r.stderr[-2000:]}")


def source_info(path: Path) -> dict:
    with av.open(str(path)) as c:
        if not c.streams.video:
            raise ValueError(f"{path.name} has no video stream")
        if not c.streams.audio:
            raise ValueError(f"{path.name} has no audio stream")
        v, a = c.streams.video[0], c.streams.audio[0]
        return {
            "container": c.format.name,
            "videoCodec": v.codec_context.name,
            "pixFmt": v.codec_context.pix_fmt,
            "width": v.codec_context.width,
            "height": v.codec_context.height,
            "audioCodec": a.codec_context.name,
            "audioSampleRate": a.codec_context.sample_rate,
            "audioChannels": a.codec_context.channels,
        }


def make_working_copy(job: Job, ff: Tool) -> dict:
    src = job.clip
    info = source_info(src)
    pts, rate = packet_times(src)
    fps_src = float(rate)
    cfr = is_constant_frame_rate(pts, fps_src)
    remux_video = cfr and info["videoCodec"] == "h264" and info["pixFmt"] in ("yuv420p", "yuvj420p")
    copy_audio = info["audioCodec"] in BROWSER_AUDIO
    out = job.path("working.mp4")
    args = ["-i", str(src), "-map", "0:v:0", "-map", "0:a:0", "-map_metadata", "-1"]
    if remux_video:
        args += ["-c:v", "copy"]
    else:
        # CFR at the nominal source rate: frames are duplicated or dropped, never interpolated.
        args += [
            "-c:v", "libx264", "-preset", "medium", "-crf", str(job.cfg.media.working_crf),
            "-g", str(job.cfg.media.working_gop), "-bf", "0", "-pix_fmt", "yuv420p",
            "-fps_mode", "cfr", "-r", f"{rate.numerator}/{rate.denominator}",
        ]
    args += ["-c:a", "copy"] if copy_audio else ["-c:a", "aac", "-b:a", "192k"]
    args += ["-movflags", "+faststart", "-avoid_negative_ts", "make_zero", str(out)]
    _ffmpeg(ff, args)
    return {
        "source": info,
        "sourceFps": fps_src,
        "sourceFpsExact": f"{rate.numerator}/{rate.denominator}",
        "sourceConstantFrameRate": cfr,
        "videoMode": "remux" if remux_video else "encode",
        "audioMode": "copy" if copy_audio else "aac",
    }


def extract_wav(job: Job, ff: Tool, working: Path) -> dict:
    """16 kHz mono WAV whose sample 0 is the time of the first video frame."""
    sr = job.cfg.media.audio_sample_rate
    raw = job.path("audio16k.raw.wav")
    _ffmpeg(ff, ["-i", str(working), "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_f32le", str(raw)])
    x, got_sr = sf.read(raw, dtype="float32", always_2d=False)
    raw.unlink()
    if got_sr != sr:
        raise RuntimeError(f"expected {sr} Hz, got {got_sr}")
    offset = stream_start(working, "audio") - stream_start(working, "video")
    shift = int(round(offset * sr))
    if shift > 0:  # audio starts after the first frame: pad the front with silence
        x = np.concatenate([np.zeros(shift, np.float32), x])
    elif shift < 0:  # audio starts before the first frame: drop the lead-in
        x = x[-shift:]
    sf.write(job.path("audio16k.wav"), x, sr, subtype="FLOAT")
    return {"audioOffsetS": round(offset, 6), "sampleRate": sr, "samples": int(x.size)}


def estimate_snr_db(x: np.ndarray, sr: int, win_s: float = 0.05) -> float:
    """Rough speech-to-noise ratio: 90th vs 10th percentile of 50 ms frame RMS."""
    n = int(win_s * sr)
    frames = x[: x.size // n * n].reshape(-1, n)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    noise = max(float(np.percentile(rms, 10)), 1e-5)  # -100 dBFS floor: digital silence is not infinite SNR
    return float(20 * np.log10(max(float(np.percentile(rms, 90)), 1e-5) / noise))


def run(job: Job) -> dict:
    ff = find_ffmpeg(job.cfg.media.ffmpeg)
    if ff is None:
        raise RuntimeError("ffmpeg not found; run `uv run scope doctor`")
    work = make_working_copy(job, ff)
    working = job.path("working.mp4")
    pts, rate = packet_times(working)
    fps = float(rate)
    if not is_constant_frame_rate(pts, fps):
        raise RuntimeError("working copy is not constant-frame-rate; this is a bug in s01")
    num_frames = len(pts)
    wav = extract_wav(job, ff, working)
    x, sr = sf.read(job.path("audio16k.wav"), dtype="float32")
    with av.open(str(working)) as c:
        v = c.streams.video[0]
        width, height = v.codec_context.width, v.codec_context.height
    ingest = {
        **work,
        "fps": fps,
        "fpsExact": f"{rate.numerator}/{rate.denominator}",
        "numFrames": num_frames,
        "durationS": round(num_frames / fps, 6),
        "width": width,
        "height": height,
        "audio": wav,
        "audioDurationS": round(x.size / sr, 6),
        "snrDb": round(estimate_snr_db(x, sr), 2),
        "original": str(job.clip),
    }
    job.write_json("ingest.json", ingest)
    return {k: ingest[k] for k in ("videoMode", "fps", "numFrames", "durationS", "snrDb")}


STAGE = Stage(
    name="s01_ingest",
    run=run,
    outputs=["working.mp4", "audio16k.wav", "ingest.json"],
    config_keys=["media"],
    version=2,  # 2: SNR noise floor
)

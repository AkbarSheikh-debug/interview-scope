"""Locate ffmpeg/ffprobe and probe media files.

Lookup order for ffmpeg: config media.ffmpeg -> PATH -> imageio-ffmpeg bundle.
Probing uses ffprobe when present, else PyAV.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av


@dataclass(frozen=True)
class Tool:
    path: str
    origin: str  # "config" | "PATH" | "imageio-ffmpeg"


def find_ffmpeg(configured: str | None = None) -> Tool | None:
    if configured:
        return Tool(configured, "config") if Path(configured).exists() else None
    found = shutil.which("ffmpeg")
    if found:
        return Tool(found, "PATH")
    try:
        import imageio_ffmpeg

        return Tool(imageio_ffmpeg.get_ffmpeg_exe(), "imageio-ffmpeg")
    except Exception:
        return None


def find_ffprobe(configured: str | None = None) -> Tool | None:
    if configured:
        return Tool(configured, "config") if Path(configured).exists() else None
    found = shutil.which("ffprobe")
    return Tool(found, "PATH") if found else None


def ffmpeg_encoders(ffmpeg: Tool) -> set[str]:
    out = subprocess.run([ffmpeg.path, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False)
    names = set()
    for line in out.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return names


@dataclass(frozen=True)
class ProbeResult:
    duration_s: float
    width: int
    height: int
    fps: float
    fps_exact: Fraction
    constant_frame_rate: bool
    video_codec: str
    audio_codec: str | None
    audio_sample_rate: int | None
    num_frames: int | None


def probe(path: Path, ffprobe: Tool | None = None) -> ProbeResult:
    """Probe a media file. Uses ffprobe if given, else PyAV."""
    if ffprobe is not None:
        return _probe_ffprobe(path, ffprobe)
    return _probe_pyav(path)


def _probe_pyav(path: Path) -> ProbeResult:
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        a = c.streams.audio[0] if c.streams.audio else None
        avg = v.average_rate or v.base_rate or Fraction(0)
        base = v.base_rate or avg
        if c.duration is not None:
            dur = c.duration / av.time_base
        elif v.duration is not None and v.time_base is not None:
            dur = float(v.duration * v.time_base)
        else:
            dur = 0.0
        return ProbeResult(
            duration_s=float(dur),
            width=v.codec_context.width,
            height=v.codec_context.height,
            fps=float(avg),
            fps_exact=Fraction(avg),
            # Heuristic only; s01 verifies with real frame timestamps.
            constant_frame_rate=bool(avg) and abs(float(avg) - float(base)) < 1e-3,
            video_codec=v.codec_context.name,
            audio_codec=a.codec_context.name if a else None,
            audio_sample_rate=a.codec_context.sample_rate if a else None,
            num_frames=v.frames or None,
        )


def _probe_ffprobe(path: Path, ffprobe: Tool) -> ProbeResult:
    out = subprocess.run(
        [ffprobe.path, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(out.stdout)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    avg = Fraction(v.get("avg_frame_rate", "0/1")) if v.get("avg_frame_rate") != "0/0" else Fraction(0)
    base = Fraction(v.get("r_frame_rate", "0/1")) if v.get("r_frame_rate") != "0/0" else avg
    return ProbeResult(
        duration_s=float(info["format"].get("duration", 0.0)),
        width=int(v["width"]),
        height=int(v["height"]),
        fps=float(avg),
        fps_exact=avg,
        constant_frame_rate=bool(avg) and abs(float(avg) - float(base)) < 1e-3,
        video_codec=v["codec_name"],
        audio_codec=a["codec_name"] if a else None,
        audio_sample_rate=int(a["sample_rate"]) if a else None,
        num_frames=int(v["nb_frames"]) if v.get("nb_frames", "").isdigit() else None,
    )

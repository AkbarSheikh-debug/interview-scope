"""Phase 6 export: `uv run scope render`.

1. Hard-links the clip bundle (analysis.json, tracks.f32, the video, freeze/, slowmo/) into render/public/<clip-id>/.
2. Asks Node for the edit list and the export geometry (render/scripts/info.mjs runs web/src/player/editlist.ts
   and layout.ts, so the audio is cut on exactly the video's timeline).
3. Renders each composition to JPEG frames with Remotion (render/scripts/render.mjs).
4. Builds the audio track from the source audio: live sections 1:1, slow motion muted under a soft whoosh (or
   time-stretched with `export.slowmo_audio: stretch`), freezes, the resume ramp and the final screen silent; a
   short fade at every cut.
5. Encodes with h264_nvenc when the GPU and ffmpeg allow it, else libx264, and muxes AAC audio.
6. Checks A/V sync on the finished file: stream durations, audio lag against the source by cross-correlation, and
   the stage video's frame against the source frames around the mapped time.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from scope import REPO_ROOT
from scope.config import Config
from scope.media import Tool, ffmpeg_encoders, find_ffmpeg

RENDER = REPO_ROOT / "render"
COMPOSITIONS = {"wide": "Wide", "vertical": "Vertical"}
Log = Callable[[str], None]


# ------------------------------------------------------------------------------------------ setup


def node_exe() -> str:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js not found on PATH (needed for the Remotion export)")
    if not (RENDER / "node_modules" / "@remotion" / "renderer").exists():
        raise RuntimeError("render/node_modules missing: run `npm --prefix render install`")
    return node


def resolve_clip(cfg: Config, clip: str | None) -> str:
    """A clip id from an id, a bundle path, or (None) the most recently packed bundle in out/."""
    out = cfg.resolve(cfg.paths.out)
    if clip:
        p = Path(clip)
        cid = p.name if (p / "analysis.json").exists() else clip
        if not (out / cid / "analysis.json").exists():
            raise RuntimeError(f"no bundle out/{cid}/analysis.json: run `uv run scope analyze` first")
        return cid
    bundles = sorted(out.glob("*/analysis.json"), key=lambda q: q.stat().st_mtime)
    if not bundles:
        raise RuntimeError("no bundles in out/: run `uv run scope analyze CLIP --question ...` first")
    return bundles[-1].parent.name


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def link_bundle(bundle: Path, clip_id: str, video_file: str) -> Path:
    """Mirror the bundle's render inputs into render/public/<clip-id>/ with hard links (copies if linking fails).
    Rendered MP4s stay out: Remotion copies the public folder into every bundle it builds."""
    dst = RENDER / "public" / clip_id
    wanted = [bundle / "analysis.json", bundle / "tracks.f32", bundle / video_file,
              *sorted((bundle / "freeze").glob("*.png")), *sorted((bundle / "slowmo").glob("*/*.jpg"))]
    keep = set()
    for src in wanted:
        if not src.exists():
            raise RuntimeError(f"bundle file missing: {src}")
        q = dst / src.relative_to(bundle)
        keep.add(q.resolve())
        q.parent.mkdir(parents=True, exist_ok=True)
        if q.exists() and _same_file(src, q):
            continue
        if q.exists():
            q.unlink()
        try:
            os.link(src, q)
        except OSError:
            shutil.copy2(src, q)
    for q in dst.rglob("*"):
        if q.is_file() and q.resolve() not in keep:
            q.unlink()
    return dst


def edit_info(bundle: Path) -> dict:
    """Edit list, total output duration and export geometry, from the players' own TypeScript."""
    r = subprocess.run([node_exe(), str(RENDER / "scripts" / "info.mjs"), str(bundle / "analysis.json")],
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"render/scripts/info.mjs failed:\n{r.stderr[-2000:]}")
    return json.loads(r.stdout)


def output_fps(cfg: Config, source_fps: float) -> float:
    return float(cfg.export.fps or source_fps)


# ------------------------------------------------------------------------------------------ audio


def decode_audio(ff: Tool, video: Path, sr: int) -> np.ndarray:
    """Stereo float32 at `sr` whose sample 0 is the first video frame (as s01 aligns the analysis audio)."""
    from scope.stages.s01_ingest import stream_start

    cmd = [ff.path, "-hide_banner", "-loglevel", "error", "-i", str(video), "-map", "0:a:0", "-ac", "2",
           "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed: {r.stderr.decode(errors='replace')[-1500:]}")
    x = np.frombuffer(r.stdout, dtype=np.float32).reshape(-1, 2)
    shift = int(round((stream_start(video, "audio") - stream_start(video, "video")) * sr))
    if shift > 0:
        x = np.concatenate([np.zeros((shift, 2), np.float32), x])
    elif shift < 0:
        x = x[-shift:]
    return np.ascontiguousarray(x)


def whoosh(n: int, sr: int, peak_dbfs: float, seed: int = 0) -> np.ndarray:
    """A soft, deterministic air swell: noise through a one-pole low-pass whose cutoff rises and falls, under a
    sin² envelope. Synthesised here, so there is no sound asset to license."""
    if n <= 0:
        return np.zeros((0, 2), np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, 2)).astype(np.float64)
    x = np.linspace(0.0, 1.0, n)
    env = np.sin(np.pi * x) ** 2
    cutoff = 300.0 + 2700.0 * np.sin(np.pi * x)  # Hz
    alpha = 1.0 - np.exp(-2.0 * np.pi * cutoff / sr)
    y = np.empty_like(noise)
    acc = np.zeros(2)
    for i in range(n):
        acc += alpha[i] * (noise[i] - acc)
        y[i] = acc
    y *= env[:, None]
    peak = float(np.abs(y).max()) or 1.0
    return (y / peak * 10 ** (peak_dbfs / 20.0)).astype(np.float32)


def atempo_chain(rate: float) -> list[float]:
    """ffmpeg atempo takes 0.5-100 per filter: chain halvings for slower rates."""
    out: list[float] = []
    r = rate
    while r < 0.5 - 1e-9:
        out.append(0.5)
        r /= 0.5
    if abs(r - 1.0) > 1e-6 or not out:
        out.append(r)
    return out


def stretch(ff: Tool, x: np.ndarray, rate: float, sr: int, n_out: int) -> np.ndarray:
    """Time-stretch `x` to play at `rate` with its pitch kept (ffmpeg atempo), fitted to exactly n_out samples."""
    import soundfile as sf

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.wav", Path(d) / "out.wav"
        sf.write(src, x, sr, subtype="FLOAT")
        chain = ",".join(f"atempo={f:.6f}" for f in atempo_chain(rate))
        r = subprocess.run([ff.path, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-af", chain,
                            "-c:a", "pcm_f32le", str(dst)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg atempo failed: {r.stderr[-1000:]}")
        y, _ = sf.read(dst, dtype="float32", always_2d=True)
    out = np.zeros((n_out, 2), np.float32)
    m = min(n_out, len(y))
    out[:m] = y[:m, :2] if y.shape[1] >= 2 else np.repeat(y[:m], 2, axis=1)
    return out


def _fade(x: np.ndarray, n: int, start: bool, end: bool) -> np.ndarray:
    n = min(n, len(x) // 2)
    if n <= 0:
        return x
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    if start:
        x[:n] *= ramp
    if end:
        x[-n:] *= ramp[::-1]
    return x


def build_audio(segments: list[dict], total: float, src: np.ndarray, sr: int, cfg: Config,
                ff: Tool | None = None) -> np.ndarray:
    """The export's stereo audio on the output timeline."""
    ex = cfg.export
    n_total = int(round(total * sr))
    out = np.zeros((n_total, 2), np.float32)
    fade = int(round(ex.audio_fade_s * sr))
    for k, seg in enumerate(segments):
        i0 = int(round(seg["out0"] * sr))
        i1 = min(n_total, int(round(seg["out1"] * sr)))
        n = i1 - i0
        if n <= 0:
            continue
        mode = seg["mode"]
        if mode == "LIVE":
            j0 = int(round(seg["src0"] * sr))
            piece = np.zeros((n, 2), np.float32)
            avail = src[j0:j0 + n]
            piece[:len(avail)] = avail
            out[i0:i1] = _fade(piece, fade, start=i0 > 0, end=True)
        elif mode == "SLOWING":
            if ex.slowmo_audio == "stretch":
                if ff is None:
                    raise RuntimeError("slowmo_audio: stretch needs ffmpeg")
                j0, j1 = int(round(seg["src0"] * sr)), int(round(seg["src1"] * sr))
                out[i0:i1] = _fade(stretch(ff, src[j0:j1], seg["rate"], sr, n), fade, True, True)
            else:
                m = min(n, int(round(ex.whoosh_s * sr)))
                out[i0:i0 + m] = whoosh(m, sr, ex.whoosh_dbfs, seed=k)
        # FREEZE, RESUME, FINAL and ABOUT stay silent
    return out


# ------------------------------------------------------------------------------------------ render + encode


def pick_encoder(cfg: Config, ff: Tool) -> str:
    """h264_nvenc when asked or (auto) when ffmpeg has it and a 0.2 s test encode succeeds; else libx264."""
    want = cfg.export.encoder
    if want != "auto":
        return want
    if "h264_nvenc" in ffmpeg_encoders(ff):
        r = subprocess.run([ff.path, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            "color=c=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return "h264_nvenc"
    return "libx264"


def render_frames(clip_id: str, comp: str, frames_dir: Path, fps: float, cfg: Config, log: Log,
                  frame_range: tuple[int, int] | None = None, video_start_s: float = 0.0) -> dict:
    """Remotion -> JPEG sequence. Streams the renderer's progress to `log`; returns its final summary."""
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    cmd = [node_exe(), str(RENDER / "scripts" / "render.mjs"), "--clip", clip_id, "--comp", comp,
           "--out", str(frames_dir), "--fps", str(cfg.export.fps or 0),
           "--jpeg-quality", str(cfg.export.jpeg_quality), "--video-start", f"{video_start_s:.6f}"]
    if cfg.export.concurrency:
        cmd += ["--concurrency", str(cfg.export.concurrency)]
    if frame_range:
        cmd += ["--frames", f"{frame_range[0]}-{frame_range[1]}"]
    p = subprocess.Popen(cmd, cwd=RENDER, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    summary: dict = {}
    tail: list[str] = []
    assert p.stdout is not None
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-40:]
        if line.startswith("{"):
            try:
                summary = json.loads(line)
                continue
            except json.JSONDecodeError:
                pass
        if line.startswith("[render]"):
            log(f"  {line}")
    if p.wait() != 0:
        raise RuntimeError(f"Remotion render failed ({comp}):\n" + "\n".join(tail))
    return summary


def frame_pattern(frames_dir: Path) -> tuple[str, int, int]:
    """(ffmpeg pattern, first frame, count) of Remotion's element-NNNN.jpeg files; they must be consecutive."""
    files = sorted(frames_dir.glob("element-*.jpeg"))
    if not files:
        raise RuntimeError(f"no frames in {frames_dir}")
    nums = sorted(int(re.search(r"(\d+)\.jpeg$", f.name).group(1)) for f in files)  # type: ignore[union-attr]
    if nums != list(range(nums[0], nums[0] + len(nums))):
        raise RuntimeError(f"frames in {frames_dir} are not consecutive")
    pad = len(re.search(r"(\d+)\.jpeg$", files[0].name).group(1))  # type: ignore[union-attr]
    return str(frames_dir / f"element-%0{pad}d.jpeg"), nums[0], len(nums)


def encode(ff: Tool, frames_dir: Path, fps: float, wav: Path, out: Path, encoder: str, cfg: Config) -> list[str]:
    pattern, first, _count = frame_pattern(frames_dir)
    q = str(cfg.export.quality)
    if encoder == "h264_nvenc":
        venc = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", q, "-b:v", "0", "-profile:v", "high"]
    else:
        venc = ["-c:v", "libx264", "-preset", "medium", "-crf", q]
    cmd = [ff.path, "-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{fps:g}", "-start_number",
           str(first), "-i", pattern, "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", *venc,
           "-pix_fmt", "yuv420p", "-r", f"{fps:g}", "-c:a", "aac", "-b:a", cfg.export.audio_bitrate,
           "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed:\n{r.stderr[-2000:]}")
    return cmd


# ------------------------------------------------------------------------------------------ sync check


def _gray_small(rgb: np.ndarray, box: tuple[float, float, float, float], size: tuple[int, int] = (96, 54)):
    import cv2

    x, y, w, h = (int(round(v)) for v in box)
    crop = rgb[max(0, y):y + h, max(0, x):x + w]
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32)


def best_lag(x: np.ndarray, y: np.ndarray) -> int:
    """Offset of `x` inside the longer `y` by normalised cross-correlation (raw correlation favours offsets where
    `y` is louder: a 1 s window that matched at r = 0.998 peaked 17.5 ms off)."""
    x = (x - x.mean()) / (np.linalg.norm(x - x.mean()) or 1.0)
    n = len(x)
    num = np.correlate(y, x, mode="valid")
    c1 = np.concatenate([[0.0], np.cumsum(y, dtype=np.float64)])
    c2 = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    sums = c1[n:] - c1[:-n]
    var = np.maximum(c2[n:] - c2[:-n] - sums**2 / n, 1e-12)
    return int(np.argmax(num / np.sqrt(var)))


def guest_square(analysis: dict, tracks) -> tuple[float, float, float, float]:
    """Python twin of Vertical.tsx guestSquare (median face centre, every 5th frame)."""
    W, H = analysis["source"]["width"], analysis["source"]["height"]
    side = min(W, H)
    fx, fy = tracks["face_x"][::5] + tracks["face_w"][::5] / 2, tracks["face_y"][::5] + tracks["face_h"][::5] / 2
    ok = np.isfinite(fx) & np.isfinite(fy)
    # JS takes the upper median (sorted[n >> 1])
    cx = float(np.sort(fx[ok])[ok.sum() >> 1]) if ok.any() else W / 2
    cy = float(np.sort(fy[ok])[ok.sum() >> 1]) if ok.any() else H / 2
    return (max(0.0, min(W - side, cx - side / 2)), max(0.0, min(H - side, cy - side / 2)), side, side)


def check_sync(ff: Tool, mp4: Path, bundle: Path, info: dict, layout: str, cfg: Config,
               offset_s: float = 0.0, probes: int = 8) -> dict:
    """Measure A/V sync of a rendered file against the source. `offset_s` is the output time of the file's first
    frame (partial renders)."""
    import av

    from scope.schema import Analysis
    from scope.tracks import Tracks

    a = json.loads((bundle / "analysis.json").read_text(encoding="utf-8"))
    src_video = bundle / a["source"]["file"]
    fps_src = a["source"]["fps"]
    with av.open(str(mp4)) as c:
        vs, aus = c.streams.video[0], c.streams.audio[0]
        fps_out = float(vs.average_rate)
        dur_v = float(vs.frames) / fps_out if vs.frames else float(vs.duration * vs.time_base)
        dur_a = float(aus.duration * aus.time_base) if aus.duration else float(c.duration) / 1e6
    report: dict = {"file": mp4.name, "fps": fps_out, "videoS": round(dur_v, 3), "audioS": round(dur_a, 3)}
    file_end = offset_s + dur_v
    lives = [s for s in info["segments"] if s["mode"] == "LIVE"
             and min(s["out1"], file_end) - max(s["out0"], offset_s) > 2.0]
    if not lives:
        report.update(ok=abs(dur_a - dur_v) <= 0.05, note="no live section long enough to probe")
        return report
    # probe times spread over the live sections, 1 s inside their edges
    spans = [(max(s["out0"], offset_s) + 1.0, min(s["out1"], file_end) - 1.0, s) for s in lives]
    spans = [x for x in spans if x[1] > x[0]]
    total_len = sum(b - a_ for a_, b, _ in spans)
    times: list[tuple[float, dict]] = []
    for k in range(probes):
        target = (k + 0.5) / probes * total_len
        for a_, b, s in spans:
            if target <= b - a_:
                times.append((a_ + target, s))
                break
            target -= b - a_

    # audio lag by cross-correlation of 1 s windows (mono, 8 kHz is plenty)
    sr = 8000
    out_audio = decode_audio(ff, mp4, sr).mean(axis=1)
    src_audio = decode_audio(ff, src_video, sr).mean(axis=1)
    lags = []
    for t, s in times:
        st = s["src0"] + (t - s["out0"])
        i = int(round((t - offset_s) * sr))
        j = int(round(st * sr))
        w = sr // 2
        pad = int(0.05 * sr)
        x = out_audio[i - w:i + w]
        y = src_audio[j - w - pad:j + w + pad]
        if len(x) < 2 * w or len(y) < 2 * w + 2 * pad or np.std(x) < 1e-4:
            continue
        lags.append(best_lag(x, y) - pad)
    lags = [v / sr * 1000.0 for v in lags]
    report["audioLagMs"] = [round(v, 2) for v in lags]

    # video: the stage region of the output frame against source frames around the mapped time
    stage = info["layouts"][layout]["stage"]
    sbox = (stage["x"], stage["y"], stage["w"], stage["h"])
    if layout == "vertical":
        meta = Analysis.model_validate(a).tracks_meta
        tr = Tracks.read(bundle / "tracks.f32", meta)
        view = guest_square(a, tr)
    else:
        view = (0.0, 0.0, float(a["source"]["width"]), float(a["source"]["height"]))
    out_idx = [int(round((t - offset_s) * fps_out)) for t, _ in times]
    out_frames = read_frames(str(mp4), out_idx, fps_out)
    want_src = [int(round((s["src0"] + (t - s["out0"])) * fps_src)) for t, s in times]
    cand = sorted({w + d for w in want_src for d in range(-3, 4) if w + d >= 0})
    src_frames = read_frames(str(src_video), cand, fps_src)
    offsets = []
    for oi, w in zip(out_idx, want_src, strict=True):
        if oi not in out_frames:
            continue
        o = _gray_small(out_frames[oi], sbox)
        errs = {d: float(np.mean((o - _gray_small(src_frames[w + d], view)) ** 2))
                for d in range(-3, 4) if (w + d) in src_frames}
        if len(errs) < 7:
            continue
        lo, hi = min(errs.values()), max(errs.values())
        if hi - lo < 0.15 * hi:  # a still picture: every frame matches, nothing to learn
            continue
        offsets.append(min(errs, key=errs.get))
    report["videoFrameOffsets"] = offsets
    tol_f = cfg.export.sync_tolerance_frames
    tol_ms = cfg.export.sync_tolerance_ms
    report["ok"] = bool(
        abs(dur_a - dur_v) <= max(0.05, 2 / fps_out)
        and len(lags) >= 3 and all(abs(v) <= tol_ms for v in lags)
        and len(offsets) >= 3 and all(abs(v) <= tol_f for v in offsets))
    return report


def read_frames(path: str, indices: list[int], fps: float) -> dict[int, np.ndarray]:
    from scope.video import read_frames as _read

    return _read(path, indices, fps)


# ------------------------------------------------------------------------------------------ driver


def render(cfg: Config, clip: str | None, layouts: list[str], log: Log,
           frame_range: tuple[int, int] | None = None, check_only: bool = False) -> list[dict]:
    ff = find_ffmpeg(cfg.media.ffmpeg)
    if ff is None:
        raise RuntimeError("ffmpeg not found (config media.ffmpeg, PATH or imageio-ffmpeg)")
    clip_id = resolve_clip(cfg, clip)
    bundle = cfg.resolve(cfg.paths.out) / clip_id
    a = json.loads((bundle / "analysis.json").read_text(encoding="utf-8"))
    info = edit_info(bundle)
    fps = output_fps(cfg, a["source"]["fps"])
    encoder = pick_encoder(cfg, ff)
    link_bundle(bundle, clip_id, a["source"]["file"])
    from scope.stages.s01_ingest import stream_start

    video_start = stream_start(bundle / a["source"]["file"], "video")
    log(f"render {clip_id}: {info['total']:.2f} s output ({len(info['segments'])} edit segments), {fps:g} fps, "
        f"encoder {encoder}, slow-motion audio {cfg.export.slowmo_audio}")

    sr = cfg.export.audio_sample_rate
    work = cfg.resolve(cfg.paths.cache) / clip_id / "render"
    work.mkdir(parents=True, exist_ok=True)
    wav = work / "audio.wav"
    offset_s = frame_range[0] / fps if frame_range else 0.0
    if not check_only:
        _write_audio(cfg, ff, bundle, a, info, sr, wav, fps, frame_range)
    reports = []
    for layout in layouts:
        reports.append(_render_one(cfg, ff, clip_id, bundle, info, layout, fps, work, wav, encoder, log, frame_range,
                                   video_start, offset_s, check_only))
    return reports


def _write_audio(cfg: Config, ff: Tool, bundle: Path, a: dict, info: dict, sr: int, wav: Path, fps: float,
                 frame_range: tuple[int, int] | None) -> None:
    import soundfile as sf

    audio = build_audio(info["segments"], info["total"], decode_audio(ff, bundle / a["source"]["file"], sr), sr,
                        cfg, ff)
    if frame_range:
        audio = audio[int(round(frame_range[0] / fps * sr)):int(round((frame_range[1] + 1) / fps * sr))]
    sf.write(wav, audio, sr, subtype="FLOAT")


def _render_one(cfg: Config, ff: Tool, clip_id: str, bundle: Path, info: dict, layout: str, fps: float, work: Path,
                wav: Path, encoder: str, log: Log, frame_range: tuple[int, int] | None, video_start: float,
                offset_s: float, check_only: bool) -> dict:
    comp = COMPOSITIONS[layout]
    frames_dir = work / layout
    name = f"{layout}.mp4" if not frame_range else f"{layout}.frames-{frame_range[0]}-{frame_range[1]}.mp4"
    out = bundle / name
    summary: dict = {}
    if not check_only:
        summary = render_frames(clip_id, comp, frames_dir, fps, cfg, log, frame_range, video_start)
        encode(ff, frames_dir, fps, wav, out, encoder, cfg)
    elif not out.exists():
        raise RuntimeError(f"{out} does not exist: render it first")
    rep = check_sync(ff, out, bundle, info, layout, cfg, offset_s=offset_s)
    rep.update(layout=layout, path=str(out), encoder=encoder, frames=summary.get("frames"))
    (work / f"{layout}.sync.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"  {out.relative_to(REPO_ROOT).as_posix()}: {rep['videoS']} s video / {rep['audioS']} s audio, "
        f"audio lag {rep.get('audioLagMs')} ms, video frame offsets {rep.get('videoFrameOffsets')} "
        f"-> {'in sync' if rep['ok'] else 'OUT OF SYNC'}")
    if not cfg.export.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
    return rep

"""s14b slow-motion lead-in (full profile, display only).

For each close-up, the SLOWING section shows source times [atS, freezeS] at the close-up's slow rate. Played from
the working copy that is 25 fps footage stretched 2-8x, so each real frame is held for several output frames. Here
the real frames of that span are interpolated with RIFE v4.6 (rife-ncnn-vulkan) to one frame per output frame,
and a sharper detail layer is made around the crop with Real-ESRGAN x4plus (realesrgan-ncnn-vulkan), downsampled
to `slowmo.detail_scale`.

Rules:
- Display only. No measurement reads these frames; the player tags them INTERPOLATED.
- The grid is anchored on real frames: output frame i is at source frame a + i * step, where a is the last real
  frame at or before atS. Frames at whole-frame positions are the source frames, untouched (RIFE copies its
  inputs). When the step divides the span (out fps = source fps, the default), the last frame IS the freeze frame.
- Real-ESRGAN invents texture (it smooths skin and sharpens edges, so it can hide or add a crease). The detail
  layer blends back to the plainly scaled source over the last `slowmo.detail_fade_frames` frames, so the cut to
  the real freeze still never pops; freeze still and overlays always use the real frame.

Outputs: slowmo.json {closeUps: {index: {t0S, stepS, frames, detail, detailBox}}}, slowmo/NN/fNNN.jpg and dNNN.jpg.
Debug: s14b_slowmo.png (per close-up: first, middle and last frame around the crop, and the middle frame's detail
layer next to plain Lanczos scaling).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from scope.assets import TOOLS, ensure_tool
from scope.job import Job, Stage
from scope.video import read_frames
from scope.vram import gpu_stage


def lead_in_grid(at_s: float, freeze_s: float, fps: float, slow_rate: float, out_fps: float
                 ) -> tuple[int, int, int, float, int]:
    """(a, F, n_out, step, keep): real frames a..F go in; RIFE's directory mode puts output i at input position
    i * n_in / n_out (checked on the tool: inputs come back unchanged at whole positions, outputs past the last
    input repeat it). `keep` outputs are at or before F."""
    F = int(round(freeze_s * fps))
    a = min(max(0, math.floor(at_s * fps + 1e-6)), F - 1)
    n_in = F - a + 1
    d = slow_rate * fps / out_fps  # source frames per output frame
    n_out = max(2, int(round(n_in / d)))
    step = n_in / n_out
    keep = min(n_out, math.floor((F - a) / step + 1e-6) + 1)
    return a, F, n_out, step, keep


def detail_box(crop: list[float], pad: float, w: int, h: int) -> tuple[int, int, int]:
    """Square (x, y, side) around the crop's centre, side = pad x the crop's longer side, inside the frame."""
    x, y, cw, ch = crop
    side = int(min(round(pad * max(cw, ch)), w, h))
    side -= side % 2
    cx, cy = x + cw / 2, y + ch / 2
    x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    y0 = int(np.clip(round(cy - side / 2), 0, h - side))
    return x0, y0, side


def fade_weights(keep: int, fade: int) -> np.ndarray:
    """Weight of the Real-ESRGAN layer per frame: 1, then down to 0 on the last frame."""
    if fade <= 0:
        return np.ones(keep)
    return np.clip((keep - 1 - np.arange(keep)) / fade, 0.0, 1.0)


def edge_feather(size: int, frac: float) -> np.ndarray:
    """Per-pixel weight of the Real-ESRGAN layer: 0 at the box edge, 1 at `frac` x size inside it. At the edge the
    detail layer equals the plain frame scaled up, which is what the player draws underneath, so no seam shows
    (Real-ESRGAN shifts contrast slightly, and an unfeathered box is visible)."""
    if frac <= 0:
        return np.ones((size, size), np.float32)
    r = np.minimum(np.arange(size), np.arange(size)[::-1]).astype(np.float32) / max(1.0, frac * size)
    r = np.clip(r, 0, 1)
    r = r * r * (3 - 2 * r)  # smoothstep
    return np.minimum.outer(r, r)


def _run(cmd: list[str], what: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).splitlines()[-8:])
        raise RuntimeError(f"{what} failed (exit {r.returncode}):\n{tail}")


def rife(frames: list[np.ndarray], n_out: int, gpu: int, work: Path) -> list[np.ndarray]:
    src, dst = work / "rife_in", work / "rife_out"
    for d in (src, dst):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i, f in enumerate(frames):
        cv2.imwrite(str(src / f"{i:08d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    exe = ensure_tool("rife")
    _run([str(exe), "-i", str(src), "-o", str(dst), "-n", str(n_out), "-m", str(TOOLS["rife"].dir / "rife-v4.6"),
          "-g", str(gpu), "-f", "%08d.png"], "rife-ncnn-vulkan")
    out = sorted(dst.glob("*.png"))
    if len(out) != n_out:
        raise RuntimeError(f"rife-ncnn-vulkan wrote {len(out)} frames, expected {n_out}")
    return [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in out]


def esrgan(crops: list[np.ndarray], tile: int, gpu: int, work: Path) -> list[np.ndarray]:
    src, dst = work / "esr_in", work / "esr_out"
    for d in (src, dst):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i, c in enumerate(crops):
        cv2.imwrite(str(src / f"{i:08d}.png"), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
    exe = ensure_tool("esrgan")
    _run([str(exe), "-i", str(src), "-o", str(dst), "-n", "realesrgan-x4plus", "-s", "4", "-t", str(tile),
          "-m", str(TOOLS["esrgan"].dir / "models"), "-g", str(gpu), "-f", "png"], "realesrgan-ncnn-vulkan")
    out = [dst / f"{i:08d}.png" for i in range(len(crops))]
    missing = [p.name for p in out if not p.exists()]
    if missing:
        raise RuntimeError(f"realesrgan-ncnn-vulkan did not write {missing[:3]}")
    return [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in out]


def _jpg(path: Path, rgb: np.ndarray, q: int) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])


def _debug_sheet(rows: list[list[np.ndarray]], labels: list[str]) -> np.ndarray:
    tile = 220
    out = []
    for row, lab in zip(rows, labels, strict=True):
        tiles = [cv2.resize(t, (tile, tile), interpolation=cv2.INTER_AREA) for t in row]
        strip = np.hstack(tiles)
        cv2.putText(strip, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        out.append(strip)
    width = max(s.shape[1] for s in out)
    out = [np.pad(s, ((0, 4), (0, width - s.shape[1]), (0, 0))) for s in out]
    return cv2.cvtColor(np.vstack(out), cv2.COLOR_RGB2BGR)


def run(job: Job) -> dict:
    sc = job.cfg.slowmo
    out_dir = job.path("slowmo")
    shutil.rmtree(out_dir, ignore_errors=True)
    if not sc.enabled:
        job.write_json("slowmo.json", {"closeUps": {}})
        return {"skipped": "slowmo.enabled is false"}
    ingest = job.read_json("ingest.json")
    fps = float(ingest["fps"])
    W, H = int(ingest["width"]), int(ingest["height"])
    out_fps = sc.out_fps or job.cfg.export.fps or fps
    cus = job.read_json("closeups.json")["closeUps"]
    budget = job.cfg.gpu.stage_max_gb.get("s14b_slowmo", job.cfg.gpu.default_max_gb)

    result: dict[str, dict] = {}
    rows: list[list[np.ndarray]] = []
    labels: list[str] = []
    with tempfile.TemporaryDirectory(prefix="scope_slowmo_") as tmp, gpu_stage("s14b_slowmo", budget):
        work = Path(tmp)
        for cu in cus:
            k = int(cu["index"])
            a, F, n_out, step, keep = lead_in_grid(cu["atS"], cu["freezeS"], fps, cu["slowRate"], out_fps)
            src = read_frames(ingest["original"], list(range(a, F + 1)), fps)
            frames = rife([src[i] for i in range(a, F + 1)], n_out, sc.gpu_id, work)[:keep]
            d = out_dir / f"{k:02d}"
            d.mkdir(parents=True)
            names = []
            for i, f in enumerate(frames):
                _jpg(d / f"f{i:03d}.jpg", f, sc.jpeg_quality)
                names.append(f"slowmo/{k:02d}/f{i:03d}.jpg")
            entry: dict = {"t0S": round(a / fps, 6), "stepS": round(step / fps, 6), "frames": names}
            bx, by, side = detail_box(cu["cropBox"], sc.detail_pad, W, H)
            crops = [f[by:by + side, bx:bx + side] for f in frames]
            if sc.detail_scale > 1:
                ups = esrgan(crops, sc.esrgan_tile, sc.gpu_id, work)
                size = side * sc.detail_scale
                wts = fade_weights(keep, sc.detail_fade_frames)
                edge = edge_feather(size, sc.detail_feather)[..., None]
                dnames = []
                for i, (c, u) in enumerate(zip(crops, ups, strict=True)):
                    sharp = cv2.resize(u, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
                    plain = cv2.resize(c, (size, size), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
                    w = wts[i] * edge
                    mix = np.clip(w * sharp + (1 - w) * plain, 0, 255).astype(np.uint8)
                    _jpg(d / f"d{i:03d}.jpg", mix, sc.jpeg_quality)
                    dnames.append(f"slowmo/{k:02d}/d{i:03d}.jpg")
                entry["detail"] = dnames
                entry["detailBox"] = [bx, by, side, side]
            result[str(k)] = entry
            if job.debug:
                mid = keep // 2
                row = [crops[0], crops[mid], crops[-1]]
                if sc.detail_scale > 1:
                    row += [cv2.imread(str(d / f"d{mid:03d}.jpg"))[..., ::-1],
                            cv2.resize(crops[mid], (side * sc.detail_scale,) * 2, interpolation=cv2.INTER_LANCZOS4)]
                rows.append(row)
                labels.append(f"{k:02d} frames {a}-{F} x{1 / step:.2f} ({keep} out): first | mid | last"
                              + (" | mid ESRGAN | mid Lanczos" if sc.detail_scale > 1 else ""))
    job.write_json("slowmo.json", {"closeUps": result, "outFps": out_fps})
    if job.debug and rows:
        cv2.imwrite(str(job.debug_dir / "s14b_slowmo.png"), _debug_sheet(rows, labels))
    return {"closeUps": len(result), "frames": sum(len(e["frames"]) for e in result.values()), "outFps": out_fps}


STAGE = Stage(
    name="s14b_slowmo",
    run=run,
    outputs=["slowmo.json"],
    config_keys=["slowmo", "export.fps", "debug"],
    depends=["s01_ingest", "s14_closeups"],
    full_only=True,
)

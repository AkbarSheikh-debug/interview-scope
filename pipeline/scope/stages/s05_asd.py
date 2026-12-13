"""s05 active speaker (full profile): which visible face is talking, from sound and lips together.

Light-ASD (MIT, vendored in scope/asd_model.py) scores every frame of every face track. The recipe is the
reference Columbia demo's: the track's box centre and size median-filtered over `box_smooth_frames`, a crop
padded by `crop_scale` resized to 224 and centre-cut to 112, grey; MFCCs of the 16 kHz voice (13 coefficients,
25 ms windows every 10 ms, int16 scale); scores averaged over windows of `durations_s` seconds. The model works at
25 fps, so tracks are resampled to 25 fps by nearest frame and scores mapped back to source frames.

The score is a logit (> 0 = this face is speaking). s07_guest uses it in place of lip-gap activity to lock the
guest's voice to the guest's face. Recognition, not measurement: no on-screen number comes from it.

Outputs: asd.npz {score [D] per detection (NaN for tracks shorter than min_track_s), track [D]}
"""

from __future__ import annotations

import math

import numpy as np

from scope.asd_model import MFCC_PER_FRAME, VIDEO_FPS
from scope.job import Job, Stage
from scope.vram import gpu_stage

CROP = 224
HALF = 56  # centre 112x112 of the 224 crop


def crop_face(gray: np.ndarray, cx: float, cy: float, bs: float, cs: float) -> np.ndarray:
    """The Columbia demo's crop: the box padded with grey 110, from bs above the centre to bs(1+2cs) below,
    bs(1+cs) either side, resized to 224, centre 112x112."""
    import cv2

    h, w = gray.shape
    y0, y1 = int(cy - bs), int(cy + bs * (1 + 2 * cs))
    x0, x1 = int(cx - bs * (1 + cs)), int(cx + bs * (1 + cs))
    # the same pixels as padding the whole frame and cropping, without copying the padded frame
    out = np.full((y1 - y0, x1 - x0), 110, np.uint8)
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    face = cv2.resize(out, (CROP, CROP))
    return face[CROP // 2 - HALF : CROP // 2 + HALF, CROP // 2 - HALF : CROP // 2 + HALF]


def resample_index(frames_src: np.ndarray, fps: float) -> np.ndarray:
    """For a track's sorted source frames: the position (into frames_src) to use for each 25 fps model frame."""
    t0, t1 = frames_src[0] / fps, (frames_src[-1] + 1) / fps
    n = max(1, int(round((t1 - t0) * VIDEO_FPS)))
    want = frames_src[0] + (np.arange(n) + 0.5) / VIDEO_FPS * fps - 0.5
    pos = np.searchsorted(frames_src, want)
    pos = np.clip(pos, 0, frames_src.size - 1)
    prev = np.clip(pos - 1, 0, frames_src.size - 1)
    closer_prev = np.abs(frames_src[prev] - want) <= np.abs(frames_src[pos] - want)
    return np.where(closer_prev, prev, pos)


def mfcc_for(audio16k: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    import python_speech_features as psf

    a, b = int(round(start_s * 16000)), int(round(end_s * 16000))
    seg = audio16k[max(a, 0) : max(b, 0)]
    seg = np.pad(seg, (max(0, -a), max(0, (b - a) - seg.size - max(0, -a))))
    return psf.mfcc(seg * 32768.0, 16000, numcep=13, winlen=0.025, winstep=0.010).astype(np.float32)


def score_track(net, faces: np.ndarray, mfcc: np.ndarray, durations: list[float], device: str,
                max_batch_frames: int = 300) -> np.ndarray:
    """Mean score per 25 fps frame over every window duration (the reference recipe).

    Equal-length windows are batched, at most max_batch_frames face frames per forward pass: the first 3-D
    convolution holds 32 x 56 x 56 floats per frame (~0.4 MB), several times over, so the batch bounds VRAM."""
    import torch

    length = min((mfcc.shape[0] - mfcc.shape[0] % MFCC_PER_FRAME) / 100, faces.shape[0] / VIDEO_FPS)
    nv = int(round(length * VIDEO_FPS))
    if nv < 1:
        return np.full(faces.shape[0], np.nan, np.float32)
    mf, fv = mfcc[: nv * MFCC_PER_FRAME], faces[:nv]
    runs = []
    for dur in durations:
        wv = max(1, int(round(dur * VIDEO_FPS)))
        out = np.zeros(nv, np.float32)
        starts = list(range(0, nv, wv))
        full = [s for s in starts if s + wv <= nv]
        per = max(1, max_batch_frames // wv)
        for k in range(0, len(full), per):  # batch equal-length windows; the GRU runs per window
            group = full[k : k + per]
            v = torch.from_numpy(np.stack([fv[s : s + wv] for s in group])).float().to(device)
            a = torch.from_numpy(np.stack([mf[s * 4 : (s + wv) * 4] for s in group])).to(device)
            sc = net.score(a, v).view(len(group), wv).cpu().numpy()
            for j, s in enumerate(group):
                out[s : s + wv] = sc[j]
        for s in starts:
            if s + wv > nv:
                v = torch.from_numpy(fv[s:nv][None]).float().to(device)
                a = torch.from_numpy(mf[s * 4 : nv * 4][None]).to(device)
                out[s:nv] = net.score(a, v).cpu().numpy()
        runs.append(out)
    res = np.full(faces.shape[0], np.nan, np.float32)
    res[:nv] = np.mean(runs, axis=0)
    return res


def run(job: Job) -> dict:
    import cv2
    import torch
    from scipy.signal import medfilt

    from scope.asd_model import load
    from scope.assets import ensure
    from scope.stages.s03_transcript import load_audio
    from scope.video import frames

    ac = job.cfg.face.asd
    ingest = job.read_json("ingest.json")
    fps = ingest["fps"]
    raw = job.read_npz("faces_raw.npz")
    ident = job.read_npz("identity.npz")
    frame, lm, track = raw["frame"], raw["lm"], ident["track"]
    audio = load_audio(job, voice=True)

    # per track: sorted detections, smoothed crop geometry, the 25 fps resampling
    plan: dict[int, dict] = {}
    need: dict[int, list[tuple[int, int]]] = {}  # source frame -> [(track, slot)]
    min_frames = max(2, int(math.ceil(ac.min_track_s * fps)))
    for t in np.unique(track):
        dets = np.flatnonzero(track == t)
        dets = dets[np.argsort(frame[dets], kind="stable")]
        if dets.size < min_frames:
            continue
        pts = lm[dets]
        x0, y0, x1, y1 = pts[:, :, 0].min(1), pts[:, :, 1].min(1), pts[:, :, 0].max(1), pts[:, :, 1].max(1)
        k = ac.box_smooth_frames if ac.box_smooth_frames % 2 else ac.box_smooth_frames + 1
        k = min(k, dets.size if dets.size % 2 else dets.size - 1)
        s = medfilt(np.maximum(y1 - y0, x1 - x0) / 2, k)
        cx, cy = medfilt((x0 + x1) / 2, k), medfilt((y0 + y1) / 2, k)
        pos = resample_index(frame[dets], fps)
        plan[int(t)] = {"dets": dets, "pos": pos, "cx": cx, "cy": cy, "s": s,
                        "faces": np.zeros((pos.size, 2 * HALF, 2 * HALF), np.uint8)}
        for slot, p in enumerate(pos):
            need.setdefault(int(frame[dets[p]]), []).append((int(t), slot))
    if need:
        last = max(need)
        for i, bgr in frames(job.path("working.mp4"), "bgr24"):
            if i in need:
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                for t, slot in need[i]:
                    pl = plan[t]
                    p = pl["pos"][slot]
                    pl["faces"][slot] = crop_face(gray, pl["cx"][p], pl["cy"][p], pl["s"][p], ac.crop_scale)
            if i >= last:
                break

    score = np.full(frame.size, np.nan, np.float32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    budget = job.cfg.gpu.stage_max_gb.get("s05_asd", job.cfg.gpu.default_max_gb)
    with gpu_stage("s05_asd", budget):
        net = load(ensure("light_asd"), device)
        for _t, pl in plan.items():
            f = frame[pl["dets"]]
            start_s, end_s = f[0] / fps, (f[-1] + 1) / fps
            s25 = score_track(net, pl["faces"], mfcc_for(audio, start_s, end_s), list(ac.durations_s), device,
                              ac.max_batch_frames)
            # back to source frames: each detection takes the 25 fps frame covering its time
            t25 = np.clip(((f + 0.5) / fps - start_s) * VIDEO_FPS, 0, s25.size - 1).astype(int)
            score[pl["dets"]] = s25[t25]
        del net
    np.savez(job.path("asd.npz"), score=score, track=track.astype(np.int32))
    ok = ~np.isnan(score)
    return {"tracksScored": len(plan), "detectionsScored": int(ok.sum()),
            "speakingShare": round(float((score[ok] > 0).mean()), 3) if ok.any() else None}


STAGE = Stage(
    name="s05_asd",
    run=run,
    outputs=["asd.npz"],
    config_keys=["face.asd", "gpu"],
    depends=["s01_ingest", "s02_isolate", "s07_face", "s04_identity"],
    full_only=True,
)

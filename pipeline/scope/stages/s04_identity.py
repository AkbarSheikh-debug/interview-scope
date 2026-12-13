"""s04 identity (full profile): a face-recognition embedding per face track, so the guest is the same identity
before and after every cut and across close, wide and cutaway shots.

Tracks are the ones s07_guest builds (box IoU within a shot, `track_faces`). Every `face.identity.sample_every`-th
detection of a track (at most `max_per_track`) is aligned and embedded with SFace (OpenCV Zoo, Apache-2.0) through
cv2.FaceRecognizerSF on the CPU. Alignment uses MediaPipe's points in YuNet's 5-point order (eye on the image's
left first, then the other eye, nose tip, image-left mouth corner, image-right mouth corner), so no extra face
detector is needed. A track's embedding is the normalised mean of its samples; faces narrower than
`min_face_px` are not embedded (s07_guest groups those by colour histogram, as in the fast profile).

Outputs: identity.npz {track [D] per detection, track_ids [K], emb [K,128], samples [K]}; debug: s04_identity.png
"""

from __future__ import annotations

import cv2
import numpy as np

from scope.assets import ensure
from scope.job import Job, Stage
from scope.video import frames

NOSE_TIP, MOUTH_L, MOUTH_R = 1, 61, 291


def yunet_row(lm: np.ndarray) -> np.ndarray:
    """MediaPipe landmarks [478,2] -> the 1x15 YuNet face row FaceRecognizerSF.alignCrop expects."""
    from scope.stages.s07_guest import LEFT_EYE, RIGHT_EYE

    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    el, er = lm[list(LEFT_EYE)].mean(0), lm[list(RIGHT_EYE)].mean(0)
    pts = np.concatenate([el, er, lm[NOSE_TIP], lm[MOUTH_L], lm[MOUTH_R]])
    return np.array([[x0, y0, x1 - x0, y1 - y0, *pts, 1.0]], np.float32)


def make_recognizer():
    return cv2.FaceRecognizerSF.create(str(ensure("sface")), "")


def embed(rec, bgr: np.ndarray, lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unit-norm 128-d embedding, 112x112 aligned crop)."""
    crop = rec.alignCrop(bgr, yunet_row(lm))
    f = rec.feature(crop).reshape(-1).astype(np.float64)
    return f / (np.linalg.norm(f) + 1e-12), crop


def pick_samples(track: np.ndarray, frame: np.ndarray, width: np.ndarray, every: int, max_per: int,
                 min_px: float) -> dict[int, list[int]]:
    """Frame -> detection indices to embed: every `every`-th wide-enough detection of each track, evenly thinned."""
    want: dict[int, list[int]] = {}
    for t in np.unique(track):
        idx = np.flatnonzero((track == t) & (width >= min_px))
        idx = idx[np.argsort(frame[idx], kind="stable")][::every]
        if idx.size > max_per:
            idx = idx[np.linspace(0, idx.size - 1, max_per).round().astype(int)]
        for d in idx:
            want.setdefault(int(frame[d]), []).append(int(d))
    return want


def run(job: Job) -> dict:
    from scope.stages.s07_guest import box_of, track_faces

    fc, ic = job.cfg.face, job.cfg.face.identity
    raw = job.read_npz("faces_raw.npz")
    shots = job.read_json("shots_raw.json")["shots"]
    frame, lm = raw["frame"], raw["lm"]
    if frame.size == 0:
        raise RuntimeError("no faces found in the clip")
    boxes = np.stack([box_of(x) for x in lm])
    track = track_faces(frame, boxes, shots, fc.track_iou, fc.max_gap_frames)
    want = pick_samples(track, frame, boxes[:, 2] - boxes[:, 0], ic.sample_every, ic.max_per_track, ic.min_face_px)
    rec = make_recognizer()
    feats: dict[int, list[np.ndarray]] = {}
    crops: dict[int, list[np.ndarray]] = {}
    last = max(want) if want else -1
    for i, bgr in frames(job.path("working.mp4"), "bgr24"):
        for d in want.get(i, []):
            f, crop = embed(rec, bgr, lm[d])
            t = int(track[d])
            feats.setdefault(t, []).append(f)
            if len(crops.setdefault(t, [])) < 6:
                crops[t].append(crop)
        if i >= last:
            break
    ids = sorted(feats)
    emb = np.zeros((len(ids), 128), np.float32)
    for k, t in enumerate(ids):
        m = np.mean(feats[t], axis=0)
        emb[k] = m / (np.linalg.norm(m) + 1e-12)
    np.savez(job.path("identity.npz"), track=track.astype(np.int32), track_ids=np.asarray(ids, np.int32), emb=emb,
             samples=np.asarray([len(feats[t]) for t in ids], np.int32))
    sim = emb @ emb.T if ids else np.zeros((0, 0))
    if job.debug and ids:
        _sheet(job, ids, crops, sim)
    off = sim[~np.eye(len(ids), dtype=bool)] if len(ids) > 1 else np.array([])
    return {"tracks": int(np.unique(track).size), "embeddedTracks": len(ids),
            "samples": int(sum(len(v) for v in feats.values())),
            "maxCrossTrackCosine": round(float(off.max()), 3) if off.size else None}


def _sheet(job: Job, ids: list[int], crops: dict[int, list[np.ndarray]], sim: np.ndarray) -> None:
    rows = []
    for k, t in enumerate(ids[:12]):
        tiles = [*crops[t], *[np.zeros((112, 112, 3), np.uint8)] * (6 - len(crops[t]))]
        label = np.zeros((112, 260, 3), np.uint8)
        cv2.putText(label, f"track {t}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        best = [(float(sim[k, j]), ids[j]) for j in range(len(ids)) if j != k]
        for n, (s, o) in enumerate(sorted(best, reverse=True)[:3]):
            cv2.putText(label, f"cos {s:+.2f} vs {o}", (6, 52 + n * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (82, 217, 169) if s >= job.cfg.face.identity.min_cosine else (180, 180, 180), 1, cv2.LINE_AA)
        rows.append(np.hstack([label, *tiles]))
    cv2.imwrite(str(job.debug_dir / "s04_identity.png"), np.vstack(rows))


STAGE = Stage(
    name="s04_identity",
    run=run,
    outputs=["identity.npz"],
    config_keys=["face.identity", "face.track_iou", "face.max_gap_frames"],
    depends=["s01_ingest", "s04_shots", "s07_face"],
    full_only=True,
)

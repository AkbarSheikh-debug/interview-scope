"""s10 body (fast profile): open palms from MediaPipe Hand Landmarker, for close-up 05 ("Both palms open").

Only hands near the guest count: wrist within `body.search_face_widths` face widths of the guest face centre
horizontally and below the top of the face, so an interviewer's gestures on screen are ignored.
A finger is extended when tip-to-wrist / pip-to-wrist >= `body.finger_extended_ratio`; a hand's open score is
extended fingers / 5; palms_open_score = the lower of the two hands' scores (0 with fewer than two hands).
Palm orientation (facing the camera or not) is not judged in the fast profile.

Full profile adds MediaPipe Pose Landmarker (full) on the same frames; the pose whose nose is nearest the guest's
face centre (within a face width) is the guest's. shoulder_shrug_vel = upward velocity of the shoulders' mean
height (landmarks 11/12) and hand_energy = mean speed of the visible wrists (15/16, visibility >= 0.5), both
after a `pose_smooth_s` moving mean, in eye-distances per second, never across a cut.

Outputs: body.npz (palms_open_score, hands_near_guest; full: shoulder_shrug_vel, hand_energy), body.json;
debug: s10_palms.png
"""

from __future__ import annotations

import warnings

import numpy as np

from scope.assets import ensure
from scope.filters import moving_mean
from scope.job import Job, Stage
from scope.video import frames

FINGERS = ((4, 3), (8, 6), (12, 10), (16, 14), (20, 18))  # (tip, pip); thumb uses IP
WRIST = 0


def hand_open_score(pts: np.ndarray, ratio: float) -> float:
    w = pts[WRIST]
    ext = 0
    for tip, pip in FINGERS:
        d_tip, d_pip = np.linalg.norm(pts[tip] - w), np.linalg.norm(pts[pip] - w)
        if d_pip > 0 and d_tip / d_pip >= ratio:
            ext += 1
    return ext / 5


def make_hand_landmarker(max_hands: int):
    import mediapipe as mp

    v = mp.tasks.vision
    opts = v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure("hand_landmarker"))),
        running_mode=v.RunningMode.VIDEO, num_hands=max_hands,
    )
    return v.HandLandmarker.create_from_options(opts)


def make_pose_landmarker(max_poses: int):
    import mediapipe as mp

    v = mp.tasks.vision
    opts = v.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure("pose_landmarker"))),
        running_mode=v.RunningMode.VIDEO, num_poses=max_poses,
    )
    return v.PoseLandmarker.create_from_options(opts)


def velocity(x: np.ndarray, fps: float, half: int, cuts: list[int]) -> np.ndarray:
    """d/dt of a smoothed series [T] or [T, 2], per valid run (never across a cut or a gap), units per second."""
    from scope.filters import valid_runs

    x = np.asarray(x, np.float64)
    two = x.ndim == 2
    cols = x if two else x[:, None]
    out = np.full(cols.shape, np.nan)
    for s, e in valid_runs(~np.isnan(cols).any(1), cuts):
        if e - s < 3:
            continue
        for c in range(cols.shape[1]):
            seg = moving_mean(cols[s:e, c], half)
            out[s:e, c] = np.gradient(seg) * fps
    return out if two else out[:, 0]


def pose_channels(job: Job, frames_pose: dict[int, np.ndarray], nf: int, fps: float, iod: np.ndarray,
                  cuts: list[int]) -> dict[str, np.ndarray]:
    """frames_pose: frame -> [33, 3] (x px, y px, visibility) of the guest's pose."""
    sh = np.full(nf, np.nan)
    wl, wr = np.full((nf, 2), np.nan), np.full((nf, 2), np.nan)
    for i, p in frames_pose.items():
        if min(p[11, 2], p[12, 2]) >= 0.5:
            sh[i] = (p[11, 1] + p[12, 1]) / 2
        if p[15, 2] >= 0.5:
            wl[i] = p[15, :2]
        if p[16, 2] >= 0.5:
            wr[i] = p[16, :2]
    half = max(1, int(round(job.cfg.body.pose_smooth_s / 2 * fps)))
    scale = np.where(iod > 0, iod, np.nan)
    shrug = -velocity(sh, fps, half, cuts) / scale  # + = shoulders moving up
    speeds = [np.hypot(*velocity(w, fps, half, cuts).T) / scale for w in (wl, wr)]
    with warnings.catch_warnings():  # frames without a visible wrist are all-NaN: NaN is the right answer
        warnings.simplefilter("ignore", RuntimeWarning)
        energy = np.nanmean(np.stack(speeds), axis=0)
    return {"shoulder_shrug_vel": shrug.astype(np.float32), "hand_energy": energy.astype(np.float32)}


def run(job: Job) -> dict:
    import mediapipe as mp

    bc = job.cfg.body
    ingest = job.read_json("ingest.json")
    fps, nf, W, H = ingest["fps"], ingest["numFrames"], ingest["width"], ingest["height"]
    ch = job.read_npz("face_channels.npz")
    fx, fy, fw = ch["face_x"], ch["face_y"], ch["face_w"]
    score = np.full(nf, np.nan)
    count = np.zeros(nf, np.int8)
    best: list[tuple[float, int, list[np.ndarray]]] = []
    full = job.cfg.profile == "full"
    poses: dict[int, np.ndarray] = {}
    pose_lm = make_pose_landmarker(bc.pose_max_poses) if full else None
    with make_hand_landmarker(bc.max_hands + 2) as hl:
        for i, rgb in frames(job.path("working.mp4"), "rgb24", max_width=bc.max_width):
            if np.isnan(fx[i]):
                continue
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            ts = int(round(i * 1000 / fps))
            if pose_lm is not None:
                pr = pose_lm.detect_for_video(img, ts)
                fcx, fcy = fx[i] + fw[i] / 2, fy[i] + ch["face_h"][i] / 2
                cands = []
                for pl in pr.pose_landmarks:
                    p = np.array([(q.x * W, q.y * H, q.visibility) for q in pl], np.float64)
                    d = float(np.hypot(p[0, 0] - fcx, p[0, 1] - fcy))
                    if d <= fw[i]:
                        cands.append((d, p))
                if cands:
                    poses[i] = min(cands, key=lambda c: c[0])[1]
            res = hl.detect_for_video(img, ts)
            cxf = fx[i] + fw[i] / 2
            near = []
            for hand in res.hand_landmarks:
                pts = np.array([(p.x * W, p.y * H) for p in hand], np.float64)
                if abs(pts[WRIST, 0] - cxf) <= bc.search_face_widths * fw[i] and pts[WRIST, 1] >= fy[i]:
                    near.append(pts)
            count[i] = len(near)
            scores = sorted((hand_open_score(p, bc.finger_extended_ratio) for p in near), reverse=True)
            score[i] = scores[1] if len(scores) >= 2 else 0.0
            if score[i] > 0:
                best.append((float(score[i]), i, near))
    if pose_lm is not None:
        pose_lm.close()
    half = max(1, int(round(job.cfg.display.smooth_window_s / 2 * fps)))
    smooth = moving_mean(score, half)
    extra = pose_channels(job, poses, nf, fps, ch["iod_px"].astype(np.float64),
                          job.read_json("shots_raw.json")["cuts"]) if full else {}
    np.savez(job.path("body.npz"), palms_open_score=smooth.astype(np.float32), hands_near_guest=count, **extra)
    top = sorted(best, key=lambda x: -x[0])[:8]
    job.write_json("body.json", {"framesWithTwoHands": int((count >= 2).sum()),
                                 "maxScore": float(np.nanmax(smooth)) if np.isfinite(smooth).any() else None,
                                 "topFrames": [{"frame": i, "score": s} for s, i, _ in top]})
    if job.debug:
        _contact_sheet(job, top, fps)
    out = {"framesWithTwoHands": int((count >= 2).sum()),
           "framesOpen": int((smooth >= job.cfg.candidates.palms_open_score).sum())}
    if full:
        out.update(framesWithPose=len(poses),
                   framesWithShoulders=int(np.isfinite(extra["shoulder_shrug_vel"]).sum()),
                   framesWithWrists=int(np.isfinite(extra["hand_energy"]).sum()))
    return out


def _contact_sheet(job: Job, top, fps: float) -> None:
    import cv2

    want = {i: (s, pts) for s, i, pts in top}
    tiles = []
    for i, bgr in frames(job.path("working.mp4"), "bgr24"):
        if i in want:
            s, hands = want[i]
            img = bgr.copy()
            for pts in hands:
                for x, y in pts.astype(int):
                    cv2.circle(img, (x, y), 5, (82, 217, 169), -1)
            img = cv2.resize(img, (480, int(480 * img.shape[0] / img.shape[1])))
            cv2.putText(img, f"{i / fps:.2f}s score {s:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles.append(img)
        if len(tiles) == len(want):
            break
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, len(tiles), 4)])
    cv2.imwrite(str(job.debug_dir / "s10_palms.png"), sheet)


STAGE = Stage(
    name="s10_body",
    run=run,
    outputs=["body.npz", "body.json"],
    config_keys=["profile", "body", "display", "candidates.palms_open_score"],
    depends=["s01_ingest", "s04_shots", "s07_guest"],
)

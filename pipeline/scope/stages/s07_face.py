"""s07_face: MediaPipe Face Landmarker (VIDEO mode) on every frame of the working copy, up to face.max_faces.

Stores every detection; tracking, identity and the guest lock happen in s07_guest, so tuning those
thresholds never reruns this (slow) pass.

Outputs: faces_raw.npz
  frame [D] int32, lm [D,478,2] float32 (working-copy px), bs [D,52] float32 (blendshapes),
  mat [D,4,4] float32 (facial transformation), hist [D,256] float32 (H-S colour histogram of the face),
  bs_names [52] str, num_frames, width, height
"""

from __future__ import annotations

import cv2
import numpy as np

from scope.assets import ensure
from scope.job import Job, Stage
from scope.video import frames

NUM_LANDMARKS = 478
HIST_BINS = (16, 16)


def make_landmarker(max_faces: int, video: bool = True):
    import mediapipe as mp

    v = mp.tasks.vision
    opts = v.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure("face_landmarker"))),
        running_mode=v.RunningMode.VIDEO if video else v.RunningMode.IMAGE,
        num_faces=max_faces,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return v.FaceLandmarker.create_from_options(opts)


def face_hist(rgb: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Normalised hue-saturation histogram of the face's inner box (appearance signature for identity)."""
    h, w = rgb.shape[:2]
    x0, y0 = np.clip(pts.min(axis=0), 0, [w - 1, h - 1]).astype(int)
    x1, y1 = np.clip(pts.max(axis=0), 0, [w - 1, h - 1]).astype(int)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.zeros(HIST_BINS[0] * HIST_BINS[1], np.float32)
    # inner 60% of the box: skin and features, less background and hair
    dx, dy = (x1 - x0) // 5, (y1 - y0) // 5
    crop = rgb[y0 + dy : y1 - dy, x0 + dx : x1 - dx]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).reshape(-1)
    s = hist.sum()
    return (hist / s if s > 0 else hist).astype(np.float32)


def detect_image(landmarker, rgb: np.ndarray, timestamp_ms: int | None = None) -> list[dict]:
    """All faces in one frame: landmarks px, blendshapes, transformation matrix."""
    import mediapipe as mp

    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = landmarker.detect_for_video(img, timestamp_ms) if timestamp_ms is not None else landmarker.detect(img)
    h, w = rgb.shape[:2]
    out = []
    for k, lms in enumerate(res.face_landmarks):
        pts = np.array([(p.x * w, p.y * h) for p in lms], np.float32)
        out.append({
            "lm": pts,
            "bs": np.array([c.score for c in res.face_blendshapes[k]], np.float32),
            "bs_names": [c.category_name for c in res.face_blendshapes[k]],
            "mat": np.asarray(res.facial_transformation_matrixes[k], np.float32).reshape(4, 4),
        })
    return out


def run(job: Job) -> dict:
    ingest = job.read_json("ingest.json")
    fps = ingest["fps"]
    det_frame, det_lm, det_bs, det_mat, det_hist = [], [], [], [], []
    names: list[str] = []
    with make_landmarker(job.cfg.face.max_faces) as lmk:
        for i, rgb in frames(job.path("working.mp4"), "rgb24"):
            for d in detect_image(lmk, rgb, int(round(i * 1000 / fps))):
                det_frame.append(i)
                det_lm.append(d["lm"])
                det_bs.append(d["bs"])
                det_mat.append(d["mat"])
                det_hist.append(face_hist(rgb, d["lm"]))
                names = names or d["bs_names"]
    n = len(det_frame)
    np.savez(
        job.path("faces_raw.npz"),
        frame=np.asarray(det_frame, np.int32),
        lm=np.asarray(det_lm, np.float32).reshape(n, NUM_LANDMARKS, 2),
        bs=np.asarray(det_bs, np.float32).reshape(n, -1),
        mat=np.asarray(det_mat, np.float32).reshape(n, 4, 4),
        hist=np.asarray(det_hist, np.float32).reshape(n, -1),
        bs_names=np.asarray(names),
        num_frames=ingest["numFrames"], width=ingest["width"], height=ingest["height"],
    )
    per_frame = np.bincount(np.asarray(det_frame, int), minlength=ingest["numFrames"]) if n else np.zeros(1)
    return {"detections": n, "framesWithFace": int((per_frame > 0).sum()), "maxFacesInFrame": int(per_frame.max())}


STAGE = Stage(
    name="s07_face",
    run=run,
    outputs=["faces_raw.npz"],
    config_keys=["face.max_faces"],
    depends=["s01_ingest"],
)

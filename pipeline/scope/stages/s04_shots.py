"""s04 shots: cut detection on the working copy (PySceneDetect; OpenCV histogram fallback).

Shot *kinds* (guest / wide / cutaway) need faces, so s07 labels them. Identity embeddings are full profile.
Outputs: shots_raw.json {method, cuts: [frame], shots: [{startFrame, endFrame}]}  (endFrame exclusive)
"""

from __future__ import annotations

import cv2

from scope.job import Job, Stage
from scope.video import frames


def detect_scenedetect(job: Job) -> list[int]:
    from scenedetect import AdaptiveDetector, ContentDetector, detect

    sc = job.cfg.shots
    fps = job.read_json("ingest.json")["fps"]
    min_len = max(1, int(round(sc.min_shot_s * fps)))
    det = (AdaptiveDetector(adaptive_threshold=sc.adaptive_threshold, min_scene_len=min_len)
           if sc.detector == "adaptive" else ContentDetector(threshold=sc.content_threshold, min_scene_len=min_len))
    scenes = detect(str(job.path("working.mp4")), det)
    return [s[0].get_frames() for s in scenes[1:]]


def detect_histogram(job: Job, threshold: float = 0.5) -> list[int]:
    """Cut where the HSV histogram correlation between consecutive frames drops below `threshold`."""
    cuts, prev = [], None
    for i, img in frames(job.path("working.mp4"), "bgr24", max_width=320):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < threshold:
            cuts.append(i)
        prev = h
    return cuts


def shots_from_cuts(cuts: list[int], num_frames: int) -> list[dict]:
    edges = [0, *sorted(c for c in cuts if 0 < c < num_frames), num_frames]
    return [{"startFrame": a, "endFrame": b} for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def run(job: Job) -> dict:
    n = job.read_json("ingest.json")["numFrames"]
    try:
        cuts, method = detect_scenedetect(job), f"pyscenedetect-{job.cfg.shots.detector}"
    except Exception as e:  # noqa: BLE001
        job.log(f"[s04] PySceneDetect failed ({e}); using histogram fallback")
        cuts, method = detect_histogram(job), "histogram"
    shots = shots_from_cuts(cuts, n)
    job.write_json("shots_raw.json", {"method": method, "cuts": sorted(cuts), "shots": shots})
    return {"method": method, "shots": len(shots)}


STAGE = Stage(
    name="s04_shots",
    run=run,
    outputs=["shots_raw.json"],
    config_keys=["shots"],
    depends=["s01_ingest"],
)

"""Opt-in QA: compare confirmed MX3 ROIs with native dense face boxes, never change analysis."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

COORDINATES = "working-copy source pixels, x/y/width/height"
BACKEND = "MemryX MX3 via vendor shared manager"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def vector(raw, length):
    if not isinstance(raw, list) or len(raw) != length or any(
        type(v) not in (float, int) or not math.isfinite(v) for v in raw
    ):
        raise ValueError("expected finite source-pixel coordinates")
    return list(map(float, raw))


def rectangle(raw, width, height):
    x, y, w, h = vector(raw, 4)
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width + 1e-4 or y + h > height + 1e-4:
        raise ValueError("box is outside the working copy")
    return [x, y, w, h]


def contains(box, point):
    x, y, w, h = box
    px, py = point
    return x <= px < x + w and y <= py < y + h


def validate_evidence(data, digest, count, width, height):
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("unsupported MX3 ROI evidence version")
    if data.get("coordinate_space") != COORDINATES:
        raise ValueError("ROI evidence must use working-copy source pixels")
    if data.get("backend") != BACKEND or data.get("cpu_neural_detector_fallback") is not False:
        raise ValueError("ROI evidence must declare the hardware-only detector backend")
    if data.get("scope_mesh_compatible") is not False:
        raise ValueError("ROI evidence must not claim dense-mesh compatibility")
    for key in ("video_sha256", "dfp_sha256", "post_sha256"):
        if not isinstance(data.get(key), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", data[key]):
            raise ValueError(f"invalid evidence digest: {key}")
    if data["video_sha256"].lower() != digest.lower():
        raise ValueError("ROI evidence belongs to a different working-copy video (SHA-256 mismatch)")
    rows = data.get("frames")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 48:
        raise ValueError("ROI evidence must contain 1–48 requested frames")
    seen, requests = set(), []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid evidence frame row")
        f = row.get("frame")
        if type(f) is not int or not 0 <= f < count or f in seen:
            raise ValueError("frame numbers must be unique and within the working copy")
        seen.add(f)
        roi = row.get("roi_xywh")
        x, y, w, h = rectangle(roi, width, height) if roi is not None else [0, 0, width, height]
        det = row.get("detections")
        if not isinstance(det, list) or len(det) > 8400 or any(not isinstance(d, dict) for d in det):
            raise ValueError(f"frame {f}: invalid detection list")
        boxes = [rectangle(d.get("box_xywh"), width, height) for d in det]
        for bx, by, bw, bh in boxes:
            if bx < x - 1e-4 or by < y - 1e-4 or bx + bw > x + w + 1e-4 or by + bh > y + h + 1e-4:
                raise ValueError(f"frame {f}: detection outside declared ROI")
        anchor = row.get("anchor_xy")
        idx, status = row.get("selected_index"), row.get("selection")
        if anchor is None:
            matches, expected = [], "unrequested"
        else:
            anchor = vector(anchor, 2)
            if not contains([x, y, w, h], anchor):
                raise ValueError(f"frame {f}: anchor outside declared ROI")
            matches = [i for i, box in enumerate(boxes) if contains(box, anchor)]
            expected = "selected" if len(matches) == 1 else ("ambiguous" if matches else "miss")
        if status != expected or (expected == "selected" and (type(idx) is not int or idx != matches[0])):
            raise ValueError(f"frame {f}: inconsistent independent ROI selection")
        if expected != "selected" and idx is not None:
            raise ValueError(f"frame {f}: missing or ambiguous ROI must not select a face")
        requests.append((f, status, boxes[idx] if idx is not None else None))
    return requests


def iou(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    r, btm = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    area = max(0.0, r - x) * max(0.0, btm - y)
    return area / (a[2] * a[3] + b[2] * b[3] - area)


def compare_frame(request, points, width, height, min_iou):
    f, selection, roi = request
    base = {"frame": f, "mx3_selection": selection, "mx3_box_xywh": roi, "native_box_xywh": None, "iou": None}
    if roi is None:
        return {**base, "status": "no_confirmed_mx3_region"}
    candidates = []
    for mesh in points:
        if not np.isfinite(mesh).all():
            continue
        x, y = np.maximum(mesh.min(axis=0), 0.0)
        r, b = np.minimum(mesh.max(axis=0), [width, height])
        if r <= x or b <= y:
            continue
        box = [float(v) for v in (x, y, r - x, b - y)]
        overlap = iou(roi, box)
        if overlap >= min_iou:
            candidates.append((overlap, box))
    if len(candidates) != 1:
        return {**base, "status": "ambiguous_native_overlap" if candidates else "no_native_overlap"}
    overlap, box = candidates[0]
    return {**base, "status": "matched_geometry", "native_box_xywh": box, "iou": overlap}


def compare_cache(job_cache: Path, evidence_path: Path, min_iou: float = 0.35) -> dict:
    if not 0 < min_iou <= 1:
        raise ValueError("minimum IoU must be greater than zero and at most one")
    ingest = json.loads((job_cache / "ingest.json").read_text(encoding="utf-8"))
    width, height, n = (ingest[k] for k in ("width", "height", "numFrames"))
    if any(type(v) is not int or v < 1 for v in (width, height, n)):
        raise ValueError("invalid working-copy geometry")
    if evidence_path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("ROI evidence exceeds 16 MiB")
    evidence_bytes = evidence_path.read_bytes()
    evidence = json.loads(evidence_bytes)
    import av

    video = job_cache / "working.mp4"
    with av.open(str(video)) as media:
        if len(media.streams.video) != 1:
            raise ValueError("expected one working-copy video stream")
        stream = media.streams.video[0]
        if (stream.width, stream.height) != (width, height) or (stream.frames and stream.frames != n):
            raise ValueError("container geometry does not match the ingest record")
    video_sha = sha256(video)
    requests = validate_evidence(evidence, video_sha, n, width, height)
    raw = job_cache / "faces_raw.npz"
    with np.load(raw, allow_pickle=False) as native:
        if tuple(int(native[k].item()) for k in ("width", "height", "num_frames")) != (width, height, n):
            raise ValueError("native measurement geometry does not match the working copy")
        frame, lm = native["frame"], native["lm"]
        if (frame.ndim != 1 or frame.dtype.kind not in "iu" or lm.dtype.kind != "f" or
                lm.shape != (len(frame), 478, 2) or np.any(frame < 0) or np.any(frame >= n)):
            raise ValueError("invalid native dense-mesh frame/geometry layout")
        values = [compare_frame(q, lm[frame == q[0]], width, height, min_iou) for q in requests]
    return {
        "version": 1, "kind": "mx3_roi_vs_native_geometry_qa",
        "working_copy": {"sha256": video_sha, "width": width, "height": height, "num_frames": n},
        "mx3_roi_evidence_sha256": hashlib.sha256(evidence_bytes).hexdigest(),
        "mx3_dfp_sha256": evidence["dfp_sha256"], "mx3_post_sha256": evidence["post_sha256"],
        "native_dense_archive_sha256": sha256(raw), "min_iou": min_iou,
        "native_landmark_stage_separate": True, "identity_inferred": False,
        "measurements_changed": False, "frames": values,
    }

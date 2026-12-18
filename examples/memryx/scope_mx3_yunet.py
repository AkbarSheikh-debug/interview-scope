"""Optional MX3 YuNet ROI evidence; no identity, mesh, or deception inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

SIDE = 640
PORTS = ("258", "260", "262", "264", "266", "268", "270", "272", "274", "276", "278", "280")
POST_INPUT_NAMES = frozenset(PORTS)
PREVIEW_MAX = 48


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode_region(image: np.ndarray, roi: list[int] | None) -> tuple[np.ndarray, tuple[int, int, int, int, float]]:
    height, width = image.shape[:2]
    x, y, rw, rh = list(map(int, roi)) if roi is not None else (0, 0, width, height)
    if x < 0 or y < 0 or rw < 1 or rh < 1 or x + rw > width or y + rh > height:
        raise ValueError("ROI must be within source pixels")
    side_factor = min(1.0, SIDE / rw, SIDE / rh)
    scaled = cv2.resize(image[y:y + rh, x:x + rw], (round(rw * side_factor), round(rh * side_factor)),
                        interpolation=cv2.INTER_AREA) if side_factor < 1.0 else image[y:y + rh, x:x + rw]
    window = np.zeros((SIDE, SIDE, 3), np.uint8)
    h, w = scaled.shape[:2]
    window[:h, :w] = scaled
    return window, (x, y, rw, rh, side_factor)


def decode(stem: Path, session: ort.InferenceSession, transform: tuple[int, int, int, int, float],
           anchor: list[float] | None, threshold: float) -> dict:
    slots = session.get_inputs()
    if frozenset(slot.name for slot in slots) != POST_INPUT_NAMES:
        raise ValueError("DFP and postprocessing graph do not match the supported YuNet contract")
    raw = {s.name: np.fromfile(Path(str(stem) + f".{PORTS.index(s.name)}.mx3.f32"), dtype="<f4").reshape(s.shape)
           for s in slots}
    # The accelerator already ran the detector. The supplied ONNX contains reshape/transpose/sigmoid only.
    expected_names = [f"{kind}_{stride}" for kind in ("cls", "obj", "bbox", "kps") for stride in (8, 16, 32)]
    out = session.run(expected_names, raw)
    x0, y0, width, height, factor = transform
    boxes, scores, points = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        cls, obj = out[i][0, :, 0], out[i + 3][0, :, 0]
        rect, kps = out[i + 6][0], out[i + 9][0]
        certainty = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
        for j in np.flatnonzero(certainty >= threshold):
            row, col = divmod(j, SIDE // stride)
            w, h = np.exp(np.clip(rect[j, 2:4], -10, 10)) * stride / factor
            x = x0 + (col + rect[j, 0]) * stride / factor - w / 2
            y = y0 + (row + rect[j, 1]) * stride / factor - h / 2
            # Drop predicted centers in bottom/right padding; clamp partial boxes to the source ROI.
            if not (x0 <= x + w / 2 < x0 + width and y0 <= y + h / 2 < y0 + height):
                continue
            left, top = max(x0, x), max(y0, y)
            right, bottom = min(x0 + width, x + w), min(y0 + height, y + h)
            if right <= left or bottom <= top:
                continue
            boxes.append([float(q) for q in (left, top, right - left, bottom - top)])
            scores.append(float(certainty[j]))
            xy = kps[j].reshape(5, 2)
            points.append([[float(px), float(py)] for px, py in
                           (xy + np.array([col, row])) * stride / factor + np.array([x0, y0])])
    keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.3) if boxes else []
    det = [{"box_xywh": boxes[i], "score": scores[i], "five_points_xy": points[i]}
           for i in np.asarray(keep, dtype=int).reshape(-1)]
    # A detector score is not identity. With an anchor, accept exactly one containing detection.
    selected, status = select_detection(det, anchor)
    return {"detections": det, "selected_index": selected, "selection": status}


def select_detection(detections: list[dict], anchor: list[float] | None) -> tuple[int | None, str]:
    if anchor is None:
        return None, "unrequested"
    matched = [i for i, d in enumerate(detections) if inside(anchor, d["box_xywh"])]
    if len(matched) == 1:
        return matched[0], "selected"
    return None, "ambiguous" if matched else "miss"


def inside(anchor: list[float], box: list[float]) -> bool:
    px, py = anchor
    x, y, w, h = box
    return x <= px < x + w and y <= py < y + h


def run(args: argparse.Namespace) -> dict:
    requests = json.loads(args.requests.read_text(encoding="utf-8-sig"))
    if not isinstance(requests, list) or not (1 <= len(requests) <= PREVIEW_MAX):
        raise ValueError(f"expected 1–{PREVIEW_MAX} requests")
    if any(not isinstance(q.get("frame"), int) or q["frame"] < 0 for q in requests):
        raise ValueError("every request needs a nonnegative working-copy frame number")
    if not 0 < args.threshold < 1:
        raise ValueError("threshold must be between zero and one")
    movie = cv2.VideoCapture(str(args.video))
    if not movie.isOpened():
        raise RuntimeError("could not open the supplied video")
    session = ort.InferenceSession(str(args.post), providers=["CPUExecutionProvider"])
    with tempfile.TemporaryDirectory(prefix="scope-mx3-") as tmp:
        files, transforms = [], []
        try:
            for j, query in enumerate(requests):
                if not movie.set(cv2.CAP_PROP_POS_FRAMES, query["frame"]):
                    raise RuntimeError("video backend cannot seek by frame")
                ok, frame = movie.read()
                pos = int(movie.get(cv2.CAP_PROP_POS_FRAMES))
                if not ok or pos != query["frame"] + 1:
                    raise RuntimeError("working-copy frame not read at expected position")
                pixels, transform = encode_region(frame, query.get("roi_xywh"))
                p = Path(tmp) / f"frame-{j:04d}.bgr"
                p.write_bytes(pixels.tobytes())
                files.append(p)
                transforms.append(transform)
        finally:
            movie.release()
        # No CPU fallback: fail on a missing executable/device, wrong output, or timeout.
        started = subprocess.run([str(args.runner.resolve()), str(args.dfp.resolve()), *map(str, files)],
                                 capture_output=True, text=True, check=True, timeout=45)
        if "MX3 shared device=0 chips=4" not in started.stdout:
            raise RuntimeError("native process did not report expected MX3 device")
        rows = [{**q, **decode(f, session, tf, q.get("anchor_xy"), args.threshold)}
                for q, f, tf in zip(requests, files, transforms, strict=True)]
    return {"version": 1, "backend": "MemryX MX3 via vendor shared manager", "device": 0, "chips": 4,
            "coordinate_space": "working-copy source pixels, x/y/width/height",
            "video_sha256": digest(args.video), "dfp_sha256": digest(args.dfp), "post_sha256": digest(args.post),
            "cpu_neural_detector_fallback": False, "scope_mesh_compatible": False, "frames": rows}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "requests", "runner", "dfp", "post", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.65)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

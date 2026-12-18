from copy import deepcopy

import numpy as np
import pytest

from scope.mx3_qa import BACKEND, COORDINATES, compare_frame, validate_evidence

VIDEO = "a" * 64


def sample():
    return {
        "version": 1, "backend": BACKEND, "coordinate_space": COORDINATES,
        "video_sha256": VIDEO, "dfp_sha256": "b" * 64, "post_sha256": "c" * 64,
        "cpu_neural_detector_fallback": False, "scope_mesh_compatible": False,
        "frames": [{
            "frame": 2, "anchor_xy": [30, 30], "selected_index": 1, "selection": "selected",
            "detections": [{"box_xywh": [2, 2, 10, 10], "score": 0.999},
                           {"box_xywh": [20, 20, 20, 20], "score": 0.80}],
        }],
    }


def mesh(x, y, w, h):
    points = np.tile([x, y], (478, 1)).astype(float)
    points[-1] = [x + w, y + h]
    return points


def test_selection_uses_confirmed_anchor_not_score():
    assert validate_evidence(sample(), VIDEO, 10, 640, 360) == [(2, "selected", [20, 20, 20, 20])]
    data = sample()
    data["frames"][0]["selected_index"] = 0
    with pytest.raises(ValueError, match="inconsistent"):
        validate_evidence(data, VIDEO, 10, 640, 360)


def test_provenance_hash_and_declared_hardware_gate():
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_evidence(sample(), "d" * 64, 10, 640, 360)
    data = sample()
    data["cpu_neural_detector_fallback"] = True
    with pytest.raises(ValueError, match="hardware-only"):
        validate_evidence(data, VIDEO, 10, 640, 360)


@pytest.mark.parametrize("violation", ["duplicate", "frame", "box", "roi", "nan"])
def test_rejects_invalid_frame_or_geometry(violation):
    data = sample()
    row = data["frames"][0]
    if violation == "duplicate":
        data["frames"].append(deepcopy(row))
    elif violation == "frame":
        row["frame"] = 10
    elif violation == "box":
        row["detections"][0]["box_xywh"][0] = -1
    elif violation == "roi":
        row["roi_xywh"] = [20, 20, 100, 100]
    else:
        row["anchor_xy"][0] = float("nan")
    with pytest.raises(ValueError):
        validate_evidence(data, VIDEO, 10, 640, 360)


def test_preserves_missing_and_ambiguous_regions_without_guessing():
    data = sample()
    row = data["frames"][0]
    row.update(anchor_xy=[60, 60], selected_index=None, selection="miss")
    miss = validate_evidence(data, VIDEO, 10, 640, 360)[0]
    row.update(anchor_xy=[30, 30], selected_index=None, selection="ambiguous")
    row["detections"][0]["box_xywh"] = [18, 18, 20, 20]
    amb = validate_evidence(data, VIDEO, 10, 640, 360)[0]
    meshes = np.stack([mesh(20, 20, 20, 20)])
    for r in (miss, amb):
        compared = compare_frame(r, meshes, 640, 360, 0.35)
        assert compared["status"] == "no_confirmed_mx3_region"
        assert compared["iou"] is None


def test_compare_has_unique_overlap_or_explicit_gap():
    req = (2, "selected", [20, 20, 20, 20])
    meshes = np.stack([mesh(2, 2, 10, 10), mesh(21, 21, 19, 19)])
    r = compare_frame(req, meshes, 640, 360, 0.35)
    assert r["status"] == "matched_geometry" and r["iou"] == pytest.approx(0.9025)
    assert compare_frame(req, meshes[:1], 640, 360, 0.35)["status"] == "no_native_overlap"
    assert compare_frame(req, meshes[[1, 1]], 640, 360, 0.35)["status"] == "ambiguous_native_overlap"

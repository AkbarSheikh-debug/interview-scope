"""Phase 7: full-profile stages (identity, active speaker, stabilised flow, creases, glasses, pose) and GPU safety."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_stage_caps_vram_instead_of_spilling():
    """An allocation over the stage budget must fail with a clean OOM (Windows would otherwise spill into shared
    system memory, stall the GPU and reset the driver: nvlddmkm event 153 on 2026-12-14)."""
    from scope.vram import gpu_stage

    with gpu_stage("cap_test", max_gb=0.5), pytest.raises(torch.OutOfMemoryError):
        torch.empty(int(1.0e9), dtype=torch.uint8, device="cuda")  # 1 GB > 0.5 GB cap
    x = torch.empty(int(1.0e9), dtype=torch.uint8, device="cuda")  # cap lifted after the stage
    del x
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_asd_batches_stay_small():
    """Light-ASD's peak VRAM for a 60 s track stays well under its stage budget."""
    import numpy as np

    from scope.asd_model import load
    from scope.assets import ensure
    from scope.config import load_config
    from scope.stages.s05_asd import mfcc_for, score_track
    from scope.vram import gpu_stage

    ac = load_config(profile="full").face.asd
    rng = np.random.default_rng(0)
    faces = rng.integers(0, 255, (1500, 112, 112), dtype=np.uint8)
    mfcc = mfcc_for((rng.standard_normal(16000 * 61) * 0.05).astype(np.float32), 0, 60)
    with gpu_stage("asd_test", 4.0) as rec:
        net = load(ensure("light_asd"), "cuda")
        s = score_track(net, faces, mfcc, list(ac.durations_s), "cuda", ac.max_batch_frames)
        del net
    assert s.shape == (1500,) and np.isfinite(s).mean() > 0.99  # the last frame can fall past the MFCC end
    assert rec.peak_gb < 1.5


# ---------------------------------------------------------------------------------------------- vision (full)
import math  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from scope.assets import ensure  # noqa: E402
from scope.config import load_config  # noqa: E402
from scope.filters import one_euro  # noqa: E402
from scope.fixtures import REAL_DIR  # noqa: E402

REAL_CLIP = REAL_DIR / "voa_rudiger_part2.webm"
CFG = load_config(profile="full")


@pytest.fixture(scope="module")
def portrait() -> np.ndarray:
    return cv2.imread(str(ensure("test_portrait")))


def _moving_head(img: np.ndarray, n: int = 50, fps: int = 25, mouth: dict | None = None) -> list[np.ndarray]:
    """A real face moved rigidly (rotation +-4 deg, scale +-3 %, translation up to 10 px a frame); with `mouth`,
    the lips also open and close (a local vertical stretch) before the head moves."""
    h, w = img.shape[:2]
    out = []
    for k in range(n):
        t = k / fps
        src = img
        if mouth is not None:
            cx, cy, r, amp = mouth["cx"], mouth["cy"], mouth["r"], mouth["amp"]
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            wgt = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
            dy = amp * math.sin(2 * math.pi * 2.0 * t) * wgt * np.tanh((yy - cy) / (0.3 * r))
            src = cv2.remap(img, xx, (yy - dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        a = 4 * math.sin(2 * math.pi * 0.7 * t)
        s = 1 + 0.03 * math.sin(2 * math.pi * 0.5 * t)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, s)
        m[:, 2] += (10 * math.sin(2 * math.pi * 0.9 * t), 6 * math.sin(2 * math.pi * 0.6 * t + 1))
        out.append(cv2.warpAffine(src, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return out


def _stab_series(frames_bgr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    from scope.stages.s07_face import detect_image, make_landmarker
    from scope.stages.s07_guest import LEFT_EYE, RIGHT_EYE
    from scope.stages.s08_motion import farneback_fn, flow_magnitude, mouth_box, stabilised_flow

    mc, oe = CFG.motion, CFG.face.one_euro
    with make_landmarker(1) as lmk:
        lms = np.stack([detect_image(lmk, cv2.cvtColor(f, cv2.COLOR_BGR2RGB), k * 40)[0]["lm"]
                        for k, f in enumerate(frames_bgr)])
    lms = one_euro(lms, 25, oe.min_cutoff, oe.beta, oe.d_cutoff, [])
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_bgr]
    fn = farneback_fn(mc.farneback)
    stab, raw = [], []
    h, w = g[0].shape
    for k in range(1, len(g)):
        iod = float(np.linalg.norm(lms[k][list(RIGHT_EYE)].mean(0) - lms[k][list(LEFT_EYE)].mean(0)))
        stab.append(stabilised_flow(g[k - 1], g[k], lms[k], iod, mc.mouth_box_iod, fn, mc.stab_prealign_px))
        mc_ = lms[k][[61, 291, 0, 17]].mean(0)
        raw.append(flow_magnitude(g[k - 1], g[k], mouth_box(*mc_, iod, mc.mouth_box_iod, w, h), mc.farneback))
    return np.array(stab), np.array(raw)


def test_head_only_motion_reads_under_0_2_px_per_frame(portrait):
    """A synthetic clip with only head movement reads stabilised mouth motion < 0.2 px/fr."""
    stab, raw = _stab_series(_moving_head(portrait))
    assert np.median(raw) > 1.0  # the head really moves at the mouth
    assert np.median(stab) < 0.2 and np.percentile(stab, 95) < 0.2


def test_lip_motion_survives_stabilisation(portrait):
    from scope.stages.s07_face import detect_image, make_landmarker

    with make_landmarker(1, video=False) as lmk:
        lm = detect_image(lmk, cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB))[0]["lm"]
    c = lm[[61, 291, 0, 17]].mean(0)
    mouth = {"cx": float(c[0]), "cy": float(c[1]), "r": float(np.linalg.norm(lm[61] - lm[291]) * 0.6), "amp": 6.0}
    stab_lips, _ = _stab_series(_moving_head(portrait, mouth=mouth))
    stab_head, _ = _stab_series(_moving_head(portrait))
    assert np.median(stab_lips) > 5 * np.median(stab_head)
    assert np.median(stab_lips) > 0.5


def test_sface_alignment_order_and_same_face(portrait):
    """MediaPipe points in YuNet order give an upright aligned face; the same face survives rotation and scale."""
    from scope.stages.s04_identity import embed, make_recognizer
    from scope.stages.s07_face import detect_image, make_landmarker

    rec = make_recognizer()
    h, w = portrait.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 9, 0.8)
    moved = cv2.warpAffine(portrait, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    with make_landmarker(1, video=False) as lmk:
        a = detect_image(lmk, cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB))[0]["lm"]
        b = detect_image(lmk, cv2.cvtColor(moved, cv2.COLOR_BGR2RGB))[0]["lm"]
    ea, crop = embed(rec, portrait, a)
    eb, _ = embed(rec, moved, b)
    assert float(ea @ eb) > 0.8
    # upright: the eyes are in the upper half of the 112 x 112 crop, darker than the cheeks below them
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(float)
    assert g[40:56, 25:87].mean() < g[60:76, 25:87].mean()


def test_identity_grouping_uses_embeddings():
    from scope.stages.s07_guest import group_identities

    # tracks 0 and 1: same colours, different people (embeddings far); 0 and 2: same person in two shots
    track = np.array([0] * 5 + [1] * 5 + [2] * 5)
    frame = np.array(list(range(5)) + list(range(10, 15)) + list(range(20, 25)))
    hist = np.tile([1.0, 2.0, 3.0, 4.0], (15, 1))  # identical colours on every track
    e0, e1 = np.eye(4)[0], np.eye(4)[1]
    e2 = (e0 + 0.2 * e1) / np.linalg.norm(e0 + 0.2 * e1)
    ident = group_identities(track, frame, hist, 0.6, {0: e0, 1: e1, 2: e2}, 0.363)
    assert ident[0] == ident[2] != ident[1]
    assert len(set(group_identities(track, frame, hist, 0.6).values())) == 1  # fast profile: colour only


def test_au_blendshapes_exist(portrait):
    from scope.stages.s07_face import detect_image, make_landmarker
    from scope.stages.s07_guest import AU_BLENDSHAPES, au_channels

    with make_landmarker(1, video=False) as lmk:
        d = detect_image(lmk, cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB))[0]
    names = d["bs_names"]
    for shapes in AU_BLENDSHAPES.values():
        assert all(s in names for s in shapes)
    au = au_channels(d["bs"][None], names)
    assert au["au12"][0] > 0.3  # the portrait smiles
    assert all(0 <= float(v[0]) <= 1 for v in au.values())


def test_velocity_is_per_second_and_stops_at_cuts():
    from scope.stages.s10_body import velocity

    x = np.arange(50, dtype=float) * 2.0  # 2 px per frame
    v = velocity(x, 25.0, 2, [25])
    assert np.allclose(v[5:20], 50.0) and np.allclose(v[30:45], 50.0)
    y = x.copy()
    y[10] = np.nan
    assert np.isnan(velocity(y, 25.0, 1, [])[10])


def test_isolation_only_below_the_threshold():
    from scope.stages.s02_isolate import needs_isolation

    assert needs_isolation(12.0, CFG.ingest.isolate_below_snr_db)
    assert not needs_isolation(38.6, CFG.ingest.isolate_below_snr_db)  # the VOA clip passes through


# ---------------------------------------------------------------------------------------------- real frames
def _real_faces(indices: list[int]) -> dict[int, tuple[np.ndarray, list[np.ndarray]]]:
    """frame -> (grey frame, [landmarks of each face, left to right])."""
    from scope.stages.s07_face import detect_image, make_landmarker
    from scope.video import read_frames

    rgb = read_frames(str(REAL_CLIP), indices, 25.0)
    out = {}
    with make_landmarker(2, video=False) as lmk:
        for i, img in rgb.items():
            faces = sorted((d["lm"] for d in detect_image(lmk, img)), key=lambda p: float(p[:, 0].mean()))
            out[i] = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), faces)
    return out


def _eyes(lm: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    from scope.stages.s07_guest import LEFT_EYE, RIGHT_EYE

    a, b = lm[list(LEFT_EYE)].mean(0), lm[list(RIGHT_EYE)].mean(0)
    return a, b, float(np.linalg.norm(b - a))


@pytest.mark.skipif(not REAL_CLIP.exists(), reason="run `uv run scope fixtures --real` first")
def test_glasses_rim_on_the_interviewer_not_the_guest():
    """The VOA interviewer wears top-rim glasses, the guest none: the rim is found on one and not the other, and
    its tilt follows the eye line."""
    from scope.stages.s09_creases import glasses_rim

    gc = CFG.creases.glasses
    found, diffs, guest_found = 0, [], 0
    frames_ = _real_faces(list(range(0, 5000, 400)))
    for gray, faces in frames_.values():
        assert len(faces) == 2
        el, er, iod = _eyes(faces[0])
        r = glasses_rim(gray, faces[0], el, er, iod, gc)
        if math.isfinite(r["tilt"]):
            found += 1
            diffs.append(abs(r["tilt"] - math.degrees(math.atan2(er[1] - el[1], er[0] - el[0]))))
        el, er, iod = _eyes(faces[1])
        guest_found += math.isfinite(glasses_rim(gray, faces[1], el, er, iod, gc)["tilt"])
    assert found >= 0.75 * len(frames_)
    assert guest_found == 0
    assert np.median(diffs) < 2.0


@pytest.mark.skipif(not REAL_CLIP.exists(), reason="run `uv run scope fixtures --real` first")
def test_real_forehead_creases_on_a_raised_brow():
    """Frame 4750 (190.0 s): the guest's brows are raised and forehead lines are visible; frame 2932: relaxed."""
    from scope.stages.s09_creases import BROW_L, BROW_R, FOREHEAD_TOP, forehead_creases

    fr = _real_faces([4750, 2932])
    gray, faces = fr[4750]
    lm = faces[1]
    el, er, iod = _eyes(lm)
    res = forehead_creases(gray, lm, el, er, iod, CFG.creases)
    assert len(res["curves"]) >= 2
    brow = lm[list(BROW_L) + list(BROW_R)]
    for c in res["curves"]:
        # above the brows (compared at the same x along the brow line) and below the top of the forehead
        assert (c[:, 1] < np.interp(c[:, 0], *brow[np.argsort(brow[:, 0])].T)).all()
        assert (c[:, 1] > lm[FOREHEAD_TOP][1] - 0.1 * iod).all()
        assert np.ptp(c[:, 0]) >= CFG.creases.min_length_iod * iod
    gray, faces = fr[2932]
    el, er, iod = _eyes(faces[1])
    relaxed = forehead_creases(gray, faces[1], el, er, iod, CFG.creases)
    assert sum(relaxed["strengths"]) < 0.5 * sum(res["strengths"])

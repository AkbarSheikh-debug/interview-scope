"""Phase 2: face geometry on real faces, smoothing, tracking, identity, guest lock logic, mouth flow, hands."""

from __future__ import annotations

import math

import av
import cv2
import numpy as np
import pytest

from scope.assets import ensure
from scope.config import load_config
from scope.filters import moving_mean, one_euro, valid_runs
from scope.fixtures import REAL_DIR
from scope.stages.s04_shots import shots_from_cuts
from scope.stages.s07_face import detect_image, make_landmarker
from scope.stages.s07_guest import (
    L_IRIS,
    LEFT_EYE,
    R_IRIS,
    RIGHT_EYE,
    attribute_words,
    group_identities,
    head_angles,
    iou,
    track_faces,
    turns_from_labels,
)
from scope.stages.s08_motion import flow_magnitude, mouth_box
from scope.stages.s10_body import hand_open_score

REAL_CLIP = REAL_DIR / "voa_rudiger_part2.webm"


def tilt_of(face: dict) -> float:
    """Lens tilt as s07_guest computes it: the line between eye-contour centroids."""
    a, b = face["lm"][list(LEFT_EYE)].mean(axis=0), face["lm"][list(RIGHT_EYE)].mean(axis=0)
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def detect_guest(landmarker, img: np.ndarray) -> dict | None:
    """The right-most face (the guest in the VOA clip; the only face in the portrait)."""
    faces = detect_image(landmarker, img)
    return max(faces, key=lambda d: float(d["lm"][:, 0].mean())) if faces else None


def rotate_cw(img: np.ndarray, deg: float, centre: tuple[float, float]) -> np.ndarray:
    m = cv2.getRotationMatrix2D(centre, -deg, 1.0)  # OpenCV: + is counter-clockwise
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


@pytest.fixture(scope="module")
def landmarker():
    lm = make_landmarker(2, video=False)
    yield lm
    lm.close()


@pytest.fixture(scope="module")
def portrait() -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(ensure("test_portrait"))), cv2.COLOR_BGR2RGB)


def _guest_frame(t: float) -> np.ndarray:
    """The full VOA split-screen frame at time t; the guest is the right-hand face. Full frame, not a crop:
    MediaPipe's pose depends on framing (the same head read 46° of yaw on the cropped half and 36° on the full
    frame), and the pipeline runs on full frames."""
    if not REAL_CLIP.exists():
        pytest.skip("run `uv run scope fixtures --real`")
    with av.open(str(REAL_CLIP)) as c:
        for f in c.decode(video=0):
            if f.time >= t:
                img = f.to_ndarray(format="rgb24")
                return np.ascontiguousarray(img)
    raise AssertionError("clip too short")


@pytest.fixture(scope="module")
def guest_bowed() -> np.ndarray:
    return _guest_frame(12.0)  # head bowed (pitch ~31°), looking down


@pytest.fixture(scope="module")
def guest_frontal() -> np.ndarray:
    return _guest_frame(95.0)  # facing the camera


@pytest.fixture(scope="module")
def guest_slight_turn() -> np.ndarray:
    return _guest_frame(200.0)  # yaw ~ -10°


@pytest.fixture(scope="module")
def guest_profile() -> np.ndarray:
    return _guest_frame(40.0)  # head turned ~36° to the side (full-frame yaw)


# ---------------------------------------------------------------------------- geometry on real faces


@pytest.mark.parametrize("source", ["portrait", "guest_bowed", "guest_frontal", "guest_slight_turn"])
@pytest.mark.parametrize("deg", [-25.0, -12.0, 7.0, 18.0, 24.7])
def test_rotated_real_face_reads_within_1_5_degrees(request, landmarker, source, deg):
    """Phase 2 'Done when': a face rotated by a known angle reads within ±1.5° (lens tilt and head roll)."""
    img = request.getfixturevalue(source)
    base = detect_guest(landmarker, img)
    assert base, "no face in the unrotated image"
    c = tuple(base["lm"][[L_IRIS, R_IRIS]].mean(axis=0))
    rot = detect_guest(landmarker, rotate_cw(img, deg, c))
    assert rot, f"face lost at {deg}°"
    assert tilt_of(rot) - tilt_of(base) == pytest.approx(deg, abs=1.5)
    yaw0, pitch0, roll0 = head_angles(base["mat"])
    assert abs(yaw0) < load_config().face.profile_yaw_deg[0] + 4, "test frames must be where overlays show"
    roll1 = head_angles(rot["mat"])[2]
    assert math.copysign(1, roll1 - roll0) == math.copysign(1, deg), "head roll sign must match lens tilt"
    # Euler roll only equals an image rotation for a frontal head. The exact invariant: the pose change
    # R_rot @ R_base.T is a rotation about the camera axis by deg. MediaPipe meets it within ~1.6° but also
    # wobbles off-axis by up to ~13° at 25°, so 3-D pitch/yaw are coarse.
    r0, r1 = base["mat"][:3, :3], rot["mat"][:3, :3]
    rel = (r1 / np.cbrt(np.linalg.det(r1))) @ (r0 / np.cbrt(np.linalg.det(r0))).T
    assert -math.degrees(math.atan2(rel[1, 0], rel[0, 0])) == pytest.approx(deg, abs=2.0)


def test_profile_face_is_flagged_low_confidence(landmarker, guest_profile):
    """Turned ~36° (full-frame yaw): lens-tilt errors of 2-13° were measured beyond 26°, so overlays must hide."""
    cfg = load_config().face
    yaw = head_angles(detect_guest(landmarker, guest_profile)["mat"])[0]
    lo, hi = cfg.profile_yaw_deg
    conf = float(np.clip(1 - (abs(yaw) - lo) / (hi - lo), 0, 1))
    assert abs(yaw) > 30 and conf < cfg.min_landmark_conf
    # where overlays hide (conf = min_landmark_conf) must be inside the measured-accurate range (<= 26°)
    assert lo + (1 - cfg.min_landmark_conf) * (hi - lo) <= 26.0


def test_iris_468_is_on_the_image_left(landmarker, portrait):
    f = detect_image(landmarker, portrait)[0]
    assert f["lm"][L_IRIS][0] < f["lm"][R_IRIS][0]
    yaw, pitch, roll = head_angles(f["mat"])
    assert abs(yaw) < 15 and abs(roll) < 5, "frontal portrait reads near zero"


def test_smoothing_removes_jitter_on_a_still_face(portrait):
    """'No visible jitter': a still face in VIDEO mode, with sensor noise, keeps the iris centre steady."""
    lmk = make_landmarker(1, video=True)
    rng = np.random.default_rng(0)
    raw = []
    for i in range(45):
        noisy = np.clip(portrait.astype(np.int16) + rng.normal(0, 4, portrait.shape), 0, 255).astype(np.uint8)
        raw.append(detect_image(lmk, noisy, i * 40)[0]["lm"][[L_IRIS, R_IRIS]])
    lmk.close()
    raw = np.asarray(raw)
    cfg = load_config().face.one_euro
    sm = one_euro(raw, 25.0, cfg.min_cutoff, cfg.beta, cfg.d_cutoff)
    jitter_raw = float(np.abs(np.diff(raw[10:], axis=0)).mean())
    jitter_sm = float(np.abs(np.diff(sm[10:], axis=0)).mean())
    assert jitter_sm < 0.25, f"smoothed iris moves {jitter_sm:.2f} px/frame on a still face"
    assert jitter_sm < jitter_raw / 2


# ---------------------------------------------------------------------------- filters


def test_one_euro_follows_motion_and_restarts_at_cuts():
    x = np.concatenate([np.zeros(30), np.linspace(0, 100, 30), np.full(30, 100.0)])[:, None]
    y = one_euro(x, 30, 1.0, 0.05, 1.0)
    assert abs(y[-1, 0] - 100) < 0.5, "settles on the new position"
    jump = np.concatenate([np.zeros(10), np.full(10, 50.0)])[:, None]
    assert one_euro(jump, 30, 1.0, 0.05, 1.0, cuts=[10])[10, 0] == 50.0, "no smoothing across a cut"
    gap = np.concatenate([np.zeros(5), [np.nan], np.full(5, 9.0)])[:, None]
    out = one_euro(gap, 30, 1.0, 0.05, 1.0)
    assert np.isnan(out[5, 0]) and out[6, 0] == 9.0


def test_valid_runs_and_moving_mean():
    v = np.array([1, 1, 0, 1, 1, 1], bool)
    assert valid_runs(v) == [(0, 2), (3, 6)]
    assert valid_runs(v, cuts=[4]) == [(0, 2), (3, 4), (4, 6)]
    x = np.array([1.0, 3.0, np.nan, 2.0, 4.0, 6.0])
    m = moving_mean(x, 1)
    assert np.isnan(m[2]) and m[0] == 2.0 and m[4] == 4.0


# ---------------------------------------------------------------------------- tracking, identity, guest


def test_tracking_keeps_ids_and_resets_at_cuts():
    frame = np.array([0, 0, 1, 1, 2, 2, 3])
    boxes = np.array([[0, 0, 10, 10], [50, 0, 60, 10], [1, 0, 11, 10], [51, 0, 61, 10],
                      [2, 0, 12, 10], [52, 0, 62, 10], [2, 0, 12, 10]], float)
    shots = shots_from_cuts([3], 4)
    t = track_faces(frame, boxes, shots, 0.3, 2)
    assert t[0] == t[2] == t[4] and t[1] == t[3] == t[5] and t[0] != t[1]
    assert t[6] not in (t[0], t[1]), "a new shot starts new tracks"
    assert iou(np.array([0, 0, 10, 10.0]), np.array([5, 0, 15, 10.0])) == pytest.approx(1 / 3)


def test_identities_merge_across_shots_but_not_when_on_screen_together():
    rng = np.random.default_rng(1)
    a, b = rng.random(256), rng.random(256)
    hist = np.stack([a, b, a + rng.normal(0, 0.01, 256), b])
    frame = np.array([0, 0, 10, 10])
    track = np.array([0, 1, 2, 3])
    ident = group_identities(track, frame, hist, 0.6)
    assert ident[0] == ident[2] and ident[1] == ident[3] and ident[0] != ident[1]
    same_frame = group_identities(np.array([0, 1]), np.array([0, 0]), np.stack([a, a]), 0.6)
    assert same_frame[0] != same_frame[1], "two faces in one frame are two people"


def test_audio_visual_word_attribution():
    fps = 10.0
    act_a = np.full(100, 0.01)
    act_b = np.full(100, 0.01)
    act_a[0:40] = 0.2  # A talks 0-4 s
    act_b[50:90] = 0.2  # B talks 5-9 s
    act_b[95:] = np.nan  # B leaves the screen
    words = [{"startS": 1, "endS": 1.4}, {"startS": 2, "endS": 2.3}, {"startS": 6, "endS": 6.4},
             {"startS": 7, "endS": 7.2}, {"startS": 9.6, "endS": 9.8}]
    labels = attribute_words(words, {0: act_a, 1: act_b}, fps)
    assert labels[:4] == [0, 0, 1, 1]
    assert labels[4] == "OFFSCREEN", "only a still face visible: the speaker is off screen"
    assert attribute_words([], {0: act_a}, fps) == []

    # A asks a question without pauses; B's mouth twitches once (a smile, a nod) mid-question. Then B answers
    # after a pause. Per-word argmax would hand "twitch" to B; the switch cost keeps it with A.
    act_a, act_b = np.full(200, 0.004), np.full(200, 0.004)
    act_a[0:60] = 0.03
    act_b[30:34] = 0.05  # one word of twitch, 1.5x A's level
    act_b[80:150] = 0.04
    q = [{"startS": 0.2 + 0.4 * k, "endS": 0.55 + 0.4 * k} for k in range(14)]  # 0.2-5.75 s, gaps 0.05 s
    ans = [{"startS": 8.0 + 0.4 * k, "endS": 8.35 + 0.4 * k} for k in range(10)]  # after a 2.25 s pause
    labels = attribute_words(q + ans, {0: act_a, 1: act_b}, fps)
    assert labels == [0] * 14 + [1] * 10

    # The detector loses B for 4 frames mid-answer while A's mouth twitches: a dropout is not absence.
    act_b[110:114] = np.nan
    act_a[110:114] = 0.008
    labels = attribute_words(q + ans, {0: act_a, 1: act_b}, fps, dropout_frames=5)
    assert labels[14:] == [1] * 10
    # Tiny words weigh little: a 40 ms word where B is still does not flip a B sentence to A.
    tiny = [{"startS": 8.0 + 0.2 * k, "endS": 8.15 + 0.2 * k} for k in range(6)]
    tiny[3] = {"startS": 8.6, "endS": 8.64}
    act_a2, act_b2 = np.full(200, 0.004), np.full(200, 0.04)
    act_a2[86:87], act_b2[86:87] = 0.03, 0.004
    assert attribute_words(tiny, {0: act_a2, 1: act_b2}, fps) == [1] * 6
    turns = turns_from_labels(words, ["A", "A", "B", "B", "B"], 1.5)
    assert [(t["speakerId"], t["startS"], t["endS"]) for t in turns] == [("A", 1, 2.3), ("B", 6, 7.2), ("B", 9.6, 9.8)]


# ---------------------------------------------------------------------------- mouth flow, hands


def test_flow_measures_a_known_shift():
    rng = np.random.default_rng(2)
    # Textured like lips and teeth; Farneback under-reads very smooth regions.
    base = cv2.GaussianBlur((rng.random((200, 200)) * 255).astype(np.uint8), (0, 0), 1.0)
    shifted = np.roll(base, 2, axis=1)
    cfg = load_config().motion.farneback
    mag = flow_magnitude(base, shifted, (50, 50, 150, 150), cfg)
    assert mag == pytest.approx(2.0, abs=0.1)
    assert flow_magnitude(base, base, (50, 50, 150, 150), cfg) < 0.05
    assert mouth_box(5, 5, 100, (1.2, 0.8), 640, 360) is not None  # clipped at the frame edge
    assert mouth_box(-200, -200, 10, (1.2, 0.8), 640, 360) is None


def _hand(open_: bool) -> np.ndarray:
    pts = np.zeros((21, 2))
    for k, (tip, pip) in enumerate(((4, 3), (8, 6), (12, 10), (16, 14), (20, 18))):
        angle = math.radians(-60 + 30 * k)
        d = np.array([math.sin(angle), -math.cos(angle)])
        pts[pip - 1] = d * 40
        pts[pip] = d * 60
        pts[tip] = d * (100 if open_ else 45)
    return pts


def test_hand_open_score():
    assert hand_open_score(_hand(True), 1.15) == 1.0
    assert hand_open_score(_hand(False), 1.15) == 0.0

"""channels.py, tracks.f32 IO, rules, config, vram, generated TS types."""

import math
import shutil

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from scope import REPO_ROOT
from scope.channels import CHANNEL_NAMES, channels_for
from scope.config import load_config
from scope.fixtures import REEL_DIR, build_reel_fixture, tracks_expected
from scope.rules import FORBIDDEN_SIGNALS, VERDICT, find_banned
from scope.schema import FinalResult
from scope.tracks import Tracks
from scope.vram import STAGE_LOG, gpu_stage

# ---------------------------------------------------------------- channels


def test_channel_profiles():
    fast, full = channels_for("fast"), channels_for("full")
    assert fast == [n for n in full if n in fast], "fast must be a prefix-ordered subset of full"
    assert "palms_open_score" in fast, "close-up 05 needs open palms in the fast profile"
    assert "mouth_flow_iod_s" in fast
    assert "au12" not in fast and "au12" in full


def test_no_lie_folklore_channels():
    for name in CHANNEL_NAMES:
        assert not any(sig in name for sig in FORBIDDEN_SIGNALS), name


# ---------------------------------------------------------------- tracks.f32


def test_tracks_round_trip_with_nan(tmp_path):
    names = channels_for("fast")
    t = Tracks.empty(names, 50)
    rng = np.random.default_rng(0)
    for n in names:
        t[n] = rng.normal(size=50).astype(np.float32)
    t["face_x"][10:20] = np.nan
    p = tmp_path / "tracks.f32"
    t.write(p)
    assert p.stat().st_size == len(names) * 50 * 4
    back = Tracks.read(p, t.meta())
    np.testing.assert_array_equal(back.data, t.data)  # NaN == NaN for assert_array_equal
    assert back.data.dtype.str == "<f4"


def test_tracks_layout_is_channel_major_little_endian(tmp_path):
    t = Tracks.empty(["face_x", "face_y"], 3)
    t["face_x"] = np.array([1, 2, 3])
    t["face_y"] = np.array([4, 5, 6])
    p = tmp_path / "t.f32"
    t.write(p)
    assert np.frombuffer(p.read_bytes(), "<f4").tolist() == [1, 2, 3, 4, 5, 6]


def test_tracks_reject_wrong_size_and_order(tmp_path):
    t = Tracks.empty(["face_x", "face_y"], 3)
    p = tmp_path / "t.f32"
    t.write(p)
    p.write_bytes(p.read_bytes()[:-4])
    with pytest.raises(ValueError, match="bytes"):
        Tracks.read(p, t.meta())
    with pytest.raises(ValueError, match="order"):
        Tracks.empty(["face_y", "face_x"], 3).write(tmp_path / "x.f32")


def test_committed_tracks_match_generator():
    _, tracks = build_reel_fixture()
    assert (REEL_DIR / "tracks.f32").read_bytes() == tracks.data.tobytes()
    import json

    committed = json.loads((REEL_DIR / "tracks.expected.json").read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(tracks_expected(tracks)))


def test_reel_readouts_in_tracks():
    a, t = build_reel_fixture()
    fps = a.source.fps
    assert round(float(t["disp_pitch_hz"][118])) == 147
    assert round(float(t["disp_pitch_pct"][118])) == 24  # 147 Hz vs 119 Hz median -> +24%
    assert float(t["lens_tilt_deg"][round(36.33 * fps)]) == pytest.approx(24.7, abs=1e-4)
    assert math.isnan(float(t["face_x"][round(45.0 * fps)]))  # cutaway: no guest face


def test_lens_overlay_sits_on_eye_channels():
    """Close-up 04's lens line is built from the eye channels (Phase 5 checks <= 3 px on screen)."""
    a, t = build_reel_fixture()
    cu = a.close_ups[3]
    f = round(cu.freeze_s * a.source.fps)
    (lx, ly), (rx, ry) = cu.overlay.polylines[0]
    assert abs(lx - t["eye_l_x"][f]) < 0.1 and abs(ry - t["eye_r_y"][f]) < 0.1
    assert math.degrees(math.atan2(ry - ly, rx - lx)) == pytest.approx(24.7, abs=0.05)


# ---------------------------------------------------------------- rules


@pytest.mark.parametrize("text", [
    "He lied.", "a lie", "LYING", "the tell", "This tells us", "it proves", "reveals nothing",
    "was hiding", "seems nervous", "an honest answer", "truthful", "deceptive", "guilty look",
])
def test_banned_words_found(text):
    assert find_banned(text)


@pytest.mark.parametrize("text", [
    "I believe it", "Hotel lobby", "the client", "a relieved smile", "a hotel stay", "intelligence",
    "Raised brows may add emphasis to an opening word.", "The estimate is hedged with \"Maybe\".",
])
def test_banned_words_whole_word_only(text):
    assert find_banned(text) == []


def test_generated_fixture_text_is_clean():
    a, _ = build_reel_fixture()
    texts = [e.title for e in a.events] + [e.body for e in a.events]
    for c in a.close_ups:
        texts += [c.title, c.observation, c.possible_meaning, c.caption, c.metric.label]
    texts += [a.final.stance_question, a.final.stance_answer, a.final.stance_summary]
    for tx in texts:
        assert find_banned(tx) == [], tx
    for c in a.close_ups:
        assert " may " in f" {c.possible_meaning} " or " can " in f" {c.possible_meaning} ", c.possible_meaning


def test_verdict_constant_matches_schema():
    assert FinalResult.model_fields["lie_verdict"].default == VERDICT == "Inconclusive"


def test_verdict_not_configurable():
    text = (REPO_ROOT / "config.yaml").read_text(encoding="utf-8").lower()
    assert "verdict" not in text and "inconclusive" not in text


# ---------------------------------------------------------------- config


def test_config_loads_and_overrides():
    assert load_config().profile in ("fast", "full")
    assert load_config(profile="full").profile == "full"
    cfg = load_config()
    assert cfg.audio.quiet_dbfs == -40.0 and cfg.audio.quiet_min_s == 0.25
    assert cfg.closeups.count == 5


def test_config_rejects_typos(tmp_path):
    raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    raw["audio"]["quiet_dbsf"] = -40
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(p)


# ---------------------------------------------------------------- vram


def test_gpu_stage_runs_without_gpu_work():
    n = len(STAGE_LOG)
    with gpu_stage("unit_test", max_gb=1.0) as rec:
        sum(range(1000))
    assert len(STAGE_LOG) == n + 1 and rec.seconds >= 0
    with pytest.raises(ZeroDivisionError), gpu_stage("unit_test_error"):
        1 / 0  # noqa: B018
    assert STAGE_LOG[-1].name == "unit_test_error", "stage is recorded and cleaned up even on error"


# ---------------------------------------------------------------- generated TS types


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_generated_types_are_current():
    if not (REPO_ROOT / "web" / "node_modules").exists():
        pytest.skip("web dependencies not installed")
    from scope.typesgen import stale

    assert stale() == [], "run `uv run scope types`"

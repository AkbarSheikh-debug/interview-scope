import copy
import json

import pytest
from pydantic import ValidationError

from scope.fixtures import REEL_DIR, build_reel_fixture
from scope.schema import Analysis, FinalResult, PullQuote, TracksMeta


@pytest.fixture(scope="module")
def reel() -> Analysis:
    return build_reel_fixture()[0]


@pytest.fixture()
def raw(reel: Analysis) -> dict:
    return json.loads(reel.to_json())


def test_committed_fixture_matches_generator(reel: Analysis):
    assert (REEL_DIR / "analysis.json").read_text(encoding="utf-8") == reel.to_json() + "\n", (
        "fixtures/reel is stale: run `uv run scope fixtures --no-synthetic`"
    )


def test_round_trip_is_lossless(raw: dict):
    again = json.loads(Analysis.model_validate(raw).to_json())
    assert again == raw


def test_json_is_camel_case_and_keeps_null_pitch(raw: dict):
    assert "tracksMeta" in raw and "closeUps" in raw and "quietIntervals" in raw
    assert raw["words"][0]["peakF0Hz"] == 221.0
    assert None in raw["audio"]["f0Hz"], "unvoiced frames must stay null, not be dropped"
    assert len(raw["audio"]["f0Hz"]) == len(raw["audio"]["levelDbfs"])
    assert "slowClip" not in raw["closeUps"][0], "absent optionals are omitted, not null"


@pytest.mark.parametrize("verdict", ["Yes", "No", "Likely", "inconclusive", "", None])
def test_verdict_cannot_be_anything_but_inconclusive(raw: dict, verdict):
    bad = copy.deepcopy(raw)
    bad["final"]["lieVerdict"] = verdict
    with pytest.raises(ValidationError):
        Analysis.model_validate(bad)


def test_verdict_defaults_to_inconclusive():
    f = FinalResult(stance_question="q", stance_answer="a", stance_summary="s",
                    pull_quote=PullQuote(text="t", at_s=0))
    assert f.lie_verdict == "Inconclusive"


def test_unknown_fields_rejected(raw: dict):
    bad = copy.deepcopy(raw)
    bad["final"]["lieConfidence"] = 0.9
    with pytest.raises(ValidationError):
        Analysis.model_validate(bad)


def test_cards_must_cite_existing_evidence(raw: dict):
    bad = copy.deepcopy(raw)
    bad["events"][0]["evidenceIds"] = ["ev_99"]
    with pytest.raises(ValidationError, match="unknown evidence"):
        Analysis.model_validate(bad)


def test_close_ups_numbered_and_ordered(raw: dict):
    bad = copy.deepcopy(raw)
    bad["closeUps"][0]["index"], bad["closeUps"][1]["index"] = 2, 1
    with pytest.raises(ValidationError, match="numbered"):
        Analysis.model_validate(bad)


def test_times_past_the_end_rejected(raw: dict):
    bad = copy.deepcopy(raw)
    bad["words"][-1]["endS"] = 99.0
    with pytest.raises(ValidationError, match="past the end"):
        Analysis.model_validate(bad)


def test_slow_rate_limited_to_reel_values(raw: dict):
    bad = copy.deepcopy(raw)
    bad["closeUps"][0]["slowRate"] = 0.3
    with pytest.raises(ValidationError):
        Analysis.model_validate(bad)


def test_tracks_meta_rules():
    TracksMeta(num_channels=2, num_frames=10, channel_names=["face_x", "face_y"])
    with pytest.raises(ValidationError, match="order"):
        TracksMeta(num_channels=2, num_frames=10, channel_names=["face_y", "face_x"])
    with pytest.raises(ValidationError, match="not in channels.py"):
        TracksMeta(num_channels=1, num_frames=10, channel_names=["blink_rate"])
    with pytest.raises(ValidationError, match="length"):
        TracksMeta(num_channels=3, num_frames=10, channel_names=["face_x"])


def test_reel_numbers(reel: Analysis):
    assert reel.question == "Should AI companies merge?"
    assert reel.source.duration_s == 46.96
    assert [c.metric.value for c in reel.close_ups] == ["221 Hz", "3×", "152 Hz", "24.7°", "0.82"]
    assert reel.close_ups[4].wider_view and reel.close_ups[4].wider_view.label == "Both palms open"
    assert [e.category for e in reel.events][0] == "OPENING_WORDS"
    assert reel.events[-1].title == "The choice remains open"
    assert reel.final.stance_answer == "No clear endorsement"


def test_source_credit_is_optional_and_bounded(raw: dict):
    """No credit by default (the reel shows none); a set credit round-trips; empty or overlong fails."""
    assert "credit" not in raw["source"]
    r = copy.deepcopy(raw)
    r["source"]["credit"] = "Video: VOA Africa (public domain)"
    assert Analysis.model_validate(r).model_dump(by_alias=True, exclude_none=True)["source"]["credit"] == \
        r["source"]["credit"]
    for bad in ("", "x" * 121):
        r["source"]["credit"] = bad
        with pytest.raises(ValidationError):
            Analysis.model_validate(r)


def test_credit_is_kept_per_clip_and_cleared_with_empty(tmp_path):
    from scope.config import load_config
    from scope.job import Job

    cfg = load_config()
    cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"cache": tmp_path})})
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not a video")
    assert Job(clip=clip, cfg=cfg, credit="  Video: X  ").credit == "Video: X"
    assert Job(clip=clip, cfg=cfg).credit == "Video: X"  # remembered for the clip
    assert Job(clip=clip, cfg=cfg, credit="").credit is None

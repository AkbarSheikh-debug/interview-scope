"""Slow end-to-end check on a real interview: the VOA Antonio Rudiger interview, part 2 (public domain).

Split-screen remote interview: interviewer (glasses) on the left, guest on the right, both on screen all the
time. This is the case that breaks "largest face = guest" and per-word mouth comparison, so it pins down the
guest lock, word attribution, the face geometry and mouth flow on real footage.

Run with:  SCOPE_SLOW=1 uv run pytest pipeline/tests/test_real_e2e.py
Needs: `uv run scope fixtures --real` (downloads the clip, SHA-256 checked). First run takes ~10 min.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from scope import REPO_ROOT
from scope.config import load_config
from scope.job import Job, run_stages
from scope.stages import all_stages
from scope.text import norm

CLIP = REPO_ROOT / "fixtures" / "real" / "voa_rudiger_part2.webm"
QUESTION = "Where do you see your foundation in Sierra Leone within the next five years?"

pytestmark = [
    pytest.mark.skipif(os.environ.get("SCOPE_SLOW") != "1", reason="slow: set SCOPE_SLOW=1"),
    pytest.mark.skipif(not CLIP.exists(), reason="run `uv run scope fixtures --real` first"),
]

# Interviewer questions and guest answers (seconds), set from what is said in the transcript, not from the labels.
INTERVIEWER = [(32.3, 38.5), (80.4, 96.1), (113.2, 123.0), (153.5, 162.3)]
GUEST = [(0.3, 32.0), (39.3, 64.0), (66.3, 80.0), (97.8, 112.5), (123.5, 153.0), (164.8, 214.0)]


@pytest.fixture(scope="module")
def job() -> Job:
    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "hf"))
    os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "models" / "torch"))
    j = Job(clip=CLIP, cfg=load_config(), question=QUESTION, log=print)
    run_stages(j, all_stages())
    return j


def _share_guest(job: Job, spans: list[tuple[float, float]]) -> float:
    g = job.read_json("guest.json")
    words = job.read_json("transcript.json")["words"]
    lab = [s for w, s in zip(words, g["wordSpeakers"], strict=True)
           if any(a <= w["startS"] and w["endS"] <= b for a, b in spans)]
    assert len(lab) >= 20, "too few words in the spans: transcript timing changed?"
    return sum(s == g["guestSpeakerId"] for s in lab) / len(lab)


def test_question_is_transcribed(job: Job):
    text = " ".join(norm(w["text"]) for w in job.read_json("transcript.json")["words"])
    assert "where do you see your foundation in sierra leone" in text


def test_guest_is_the_right_hand_face(job: Job):
    ingest = job.read_json("ingest.json")
    ch = job.read_npz("face_channels.npz")
    cx = ch["face_x"] + ch["face_w"] / 2
    assert np.nanmedian(cx) > ingest["width"] / 2
    assert np.mean(~np.isnan(cx)) > 0.95, "the guest is on screen for the whole clip"


def test_interviewer_words_are_not_the_guests(job: Job):
    assert _share_guest(job, INTERVIEWER) <= 0.10


def test_guest_answers_are_the_guests(job: Job):
    assert _share_guest(job, GUEST) >= 0.95


def test_face_geometry_is_plausible(job: Job):
    ch = job.read_npz("face_channels.npz")
    tilt = ch["disp_tilt_deg"][~np.isnan(ch["disp_tilt_deg"])]
    assert np.percentile(np.abs(tilt), 95) < 20, "a seated guest rarely tilts more than 20 degrees"
    eye_l, eye_r = ch["eye_l_x"], ch["eye_r_x"]
    ok = ~np.isnan(eye_l) & ~np.isnan(eye_r)
    assert np.all(eye_l[ok] < eye_r[ok]), "image-left eye stays on the left"
    # Jitter, measured while the guest listens (talking moves the head for real: ~1.7 px/frame here).
    fps = job.read_json("ingest.json")["fps"]
    x, y = ch["eye_l_x"].astype(float), ch["eye_l_y"].astype(float)
    t = np.arange(x.size) / fps
    listening = np.any([(t >= a) & (t < b) for a, b in INTERVIEWER], axis=0)
    step = np.hypot(np.diff(x), np.diff(y))[listening[1:]]
    accel = np.hypot(np.diff(x, 2), np.diff(y, 2))[listening[2:]]
    assert np.nanmedian(step) < 1.0, "smoothed eye centre moves < 1 px/frame (1080p) on a listening guest"
    assert np.nanmedian(accel) < 0.5, "no frame-to-frame shake"


def test_mouth_flow_tracks_speech(job: Job):
    m = job.read_npz("motion.npz")
    flow = m["mouth_flow_px_fr"]
    fps = job.read_json("ingest.json")["fps"]
    assert np.mean(~np.isnan(flow)) > 0.95
    t = np.arange(flow.size) / fps

    def in_spans(spans):
        return np.any([(t >= a) & (t < b) for a, b in spans], axis=0)

    talking, listening = np.nanmedian(flow[in_spans(GUEST)]), np.nanmedian(flow[in_spans(INTERVIEWER)])
    assert talking > 1.5 * listening, (talking, listening)


def test_guest_pitch_baseline(job: Job):
    a = job.read_json("audio.json")
    assert 90 < a["baselineHz"] < 180, "adult male speaking voice"


# ---------------------------------------------------------------------------------------------- Phase 3


def test_analysis_bundle_is_complete(job: Job):
    from scope.schema import Analysis
    from scope.tracks import Tracks

    out = job.cfg.resolve(job.cfg.paths.out) / job.clip_id
    a = Analysis.read(out / "analysis.json")
    tr = Tracks.read(out / "tracks.f32", a.tracks_meta)
    assert a.final.lie_verdict == "Inconclusive"
    assert len(a.close_ups) == job.cfg.closeups.count
    assert job.cfg.events.min_cards <= len(a.events) <= job.cfg.events.max_cards
    assert a.events[0].category == "OPENING_WORDS" and a.events[-1].category == "CLOSING_POSITION"
    assert (out / "video.mp4").exists()
    for c in a.close_ups:
        assert (out / c.freeze_image).exists()
    assert tr["lens_tilt_deg"].shape == (a.tracks_meta.num_frames,)
    assert np.isfinite(tr["lens_tilt_deg"]).mean() > 0.8


def test_every_generated_text_passes_the_rules(job: Job):
    from scope.rules import find_banned, find_forbidden_signals

    ed = job.read_json("editorial.json")["output"]
    text = " ".join(str(v) for c in [*ed["events"], *ed["closeUps"], ed["final"]] for v in c.values())
    assert not find_banned(text) and not find_forbidden_signals(text)
    assert job.read_json("validation.json")["ok"]


def test_closeups_are_spread_and_overlays_sit_on_the_face(job: Job):
    from scope.schema import Analysis

    a = Analysis.read(job.cfg.resolve(job.cfg.paths.out) / job.clip_id / "analysis.json")
    times = [c.freeze_s for c in a.close_ups]
    assert all(b - a_ >= job.cfg.closeups.min_gap_s for a_, b in zip(times, times[1:], strict=False))
    lm = np.load(job.path("guest_landmarks.npy"), mmap_mode="r")
    for c in a.close_ups:
        x, y, w, h = c.crop_box
        zoom = a.source.height / h
        assert job.cfg.closeups.zoom_min - 0.01 <= zoom <= job.cfg.closeups.zoom_max + 0.01
        for line in c.overlay.polylines:
            for px, py in line:
                assert x - 1 <= px <= x + w + 1 and y - 1 <= py <= y + h + 1, "overlay leaves the crop"
        if c.overlay.kind == "lensLine":
            f = int(round(c.freeze_s * a.source.fps))
            assert np.allclose(c.overlay.polylines[0][0], lm[f][[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157,
                                                                  158, 159, 160, 161, 246]].mean(0), atol=3.0)


def test_final_screen_still_and_timing(job: Job):
    """Phase 5: the edit-list timings come from config, and the final screen's still is the source frame at the pull
    quote with the guest's face box inside it."""
    from PIL import Image

    from scope.schema import Analysis

    out = job.cfg.resolve(job.cfg.paths.out) / job.clip_id
    a = Analysis.read(out / "analysis.json")
    assert a.timing.resume_ramp_s == job.cfg.closeups.resume_ramp_s
    assert a.timing.final_screen_s == job.cfg.export.final_screen_s
    pq = a.final.pull_quote
    assert pq.image and (out / pq.image).exists()
    with Image.open(out / pq.image) as im:
        assert im.size == (a.source.width, a.source.height)
    assert pq.face_box is not None
    x, y, w, h = pq.face_box
    assert x >= 0 and y >= 0 and x + w <= a.source.width and y + h <= a.source.height and w > 40 and h > 40
    # the guest sits on the right half of this split-screen interview
    assert x + w / 2 > a.source.width / 2
    # the pull quote starts on a guest word
    assert any(abs(wd.start_s - pq.at_s) < 0.05 and wd.speaker_id == a.guest.speaker_id for wd in a.words)

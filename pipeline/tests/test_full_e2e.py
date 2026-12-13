"""Slow end-to-end checks of the full profile (Phase 7) on real footage.

1. fixtures/real/voa_cutaways.mp4, cut from the VOA interview (scope.fixtures.make_cutaway_clip): guest close-ups at
   a tighter scale, interviewer cutaways and wide split-screen shots over continuous audio. The guest must stay one
   identity across every cut and scale, and nothing of the guest may bleed onto the interviewer's cutaways.
2. The VOA interview itself in the full profile: active-speaker lock, real forehead creases in the debug MP4 and
   on the brow close-ups, extended channels in tracks.f32.

Run with:  SCOPE_SLOW=1 uv run pytest pipeline/tests/test_full_e2e.py   (needs `uv run scope fixtures --real`)
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from scope import REPO_ROOT
from scope.channels import channels_for
from scope.config import load_config
from scope.fixtures import CUTAWAY_SEGMENTS, REAL_DIR, make_cutaway_clip
from scope.job import Job, run_stages
from scope.schema import TracksMeta
from scope.stages import all_stages
from scope.tracks import Tracks

VOA = REAL_DIR / "voa_rudiger_part2.webm"
QUESTION = "Where do you see your foundation in Sierra Leone within the next five years?"
GUEST_SPEECH = (0.3, 32.0)  # source seconds (test_real_e2e.GUEST)
INTERVIEWER_SPEECH = (32.3, 38.5)

pytestmark = [
    pytest.mark.skipif(os.environ.get("SCOPE_SLOW") != "1", reason="slow: set SCOPE_SLOW=1"),
    pytest.mark.skipif(not VOA.exists(), reason="run `uv run scope fixtures --real` first"),
]


def _env() -> None:
    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "hf"))
    os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "models" / "torch"))


@pytest.fixture(scope="module")
def cut() -> Job:
    _env()
    clip = make_cutaway_clip(VOA)
    j = Job(clip=clip, cfg=load_config(profile="full"), question=QUESTION, log=print)
    upto = [s for s in all_stages() if s.name not in {"s06_audio"}]
    upto = upto[: [s.name for s in upto].index("s10_body") + 1]
    run_stages(j, upto)
    return j


@pytest.fixture(scope="module")
def voa() -> Job:
    _env()
    j = Job(clip=VOA, cfg=load_config(profile="full"), question=QUESTION, log=print)
    run_stages(j, all_stages())
    return j


def _shot_frames(fps: float) -> list[tuple[int, int, str]]:
    return [(int(round(a * fps)), int(round(b * fps)), kind) for a, b, kind in CUTAWAY_SEGMENTS]


def test_cuts_and_shot_kinds(cut: Job):
    face = cut.read_json("face.json")
    fps = cut.read_json("ingest.json")["fps"]
    cuts = cut.read_json("shots_raw.json")["cuts"]
    want = [a for a, _, _ in _shot_frames(fps)[1:]]
    assert len(cuts) == len(want) and all(abs(c - w) <= 2 for c, w in zip(cuts, want, strict=True))
    assert [s["kind"] for s in face["shots"]] == [k for _, _, k in CUTAWAY_SEGMENTS]


def test_guest_is_one_identity_across_cuts_and_scales(cut: Job):
    """The tight close-ups and the wide shots' right-hand face are the same identity (SFace)."""
    ch = cut.read_npz("face_channels.npz")
    fps = cut.read_json("ingest.json")["fps"]
    for a, b, kind in _shot_frames(fps):
        seen = ~np.isnan(ch["face_x"][a:b])
        if kind in ("guest", "wide"):
            assert seen.mean() > 0.9, f"guest missing in the {kind} shot {a}-{b}"
        if kind == "wide":  # the guest is the right-hand face of the split screen (1280 px wide)
            assert np.nanmedian(ch["face_x"][a:b] + ch["face_w"][a:b] / 2) > 640
        if kind == "guest":  # the close-up is tighter: a bigger face than in the wide shots
            assert np.nanmedian(ch["iod_px"][a:b]) > 1.3 * np.nanmedian(ch["iod_px"][_shot_frames(fps)[2][0]:
                                                                                     _shot_frames(fps)[2][1]])


def test_no_guest_bleed_onto_cutaways(cut: Job):
    """On the interviewer's cutaways every guest channel is NaN: nothing is measured on the wrong face."""
    fps = cut.read_json("ingest.json")["fps"]
    chans = {**cut.read_npz("face_channels.npz"), **cut.read_npz("motion.npz")}
    for a, b, kind in _shot_frames(fps):
        if kind != "cutaway":
            continue
        for name in ("face_x", "iod_px", "lens_tilt_deg", "brow_raise", "mouth_flow_px_fr", "mouth_flow_stab_px_fr",
                     "au12"):
            assert np.isnan(chans[name][a:b]).all(), f"{name} measured on the cutaway {a}-{b}"


def test_voice_is_locked_to_the_guest_face(cut: Job):
    g = cut.read_json("guest.json")
    words = cut.read_json("transcript.json")["words"]
    fps = cut.read_json("ingest.json")["fps"]
    shown = {k: [(a / fps, b / fps) for a, b, kk in _shot_frames(fps) if kk == k] for k in ("guest", "wide")}

    def labels(span, views):
        return [lab for w, lab in zip(words, g["wordSpeakers"], strict=True)
                if span[0] <= w["startS"] and w["endS"] <= span[1]
                and any(a <= w["startS"] and w["endS"] <= b for v in views for a, b in shown[v])]

    guest = labels(GUEST_SPEECH, ("guest", "wide"))
    inter = labels(INTERVIEWER_SPEECH, ("wide",))
    assert len(guest) >= 30 and len(inter) >= 5
    assert np.mean([lab == g["guestSpeakerId"] for lab in guest]) >= 0.9
    assert np.mean([lab == g["guestSpeakerId"] for lab in inter]) <= 0.1
    assert "active speaker" in g["method"]


def test_voa_full_profile_lock_and_channels(voa: Job):
    meta = TracksMeta.model_validate(voa.read_json("analysis.json")["tracksMeta"])
    tr = Tracks.read(voa.path("tracks.f32"), meta)
    assert tr.names == channels_for("full")
    seen = ~np.isnan(tr["face_x"])
    for name in ("au1", "au12", "au26", "mouth_flow_stab_px_fr", "shoulder_shrug_vel"):
        assert np.isfinite(tr[name][seen]).mean() > 0.5, name
    # the guest is framed head-and-shoulders: wrists (hand_energy) exist only when the hands come into shot
    hands = voa.read_npz("body.npz")["hands_near_guest"] > 0
    assert np.isfinite(tr["hand_energy"][hands]).mean() > 0.6
    assert np.isfinite(tr["hand_energy"][~hands]).mean() < 0.1
    assert np.isnan(tr["glasses_rim_tilt_deg"]).all()  # the guest wears no glasses
    # stabilised mouth motion is speech-driven: higher while the guest talks than while the interviewer does
    stab = tr["mouth_flow_stab_px_fr"]
    fps = voa.read_json("ingest.json")["fps"]

    def med(spans):
        idx = np.concatenate([np.arange(int(a * fps), int(b * fps)) for a, b in spans])
        return float(np.nanmedian(stab[idx]))

    assert med([(0.3, 32.0), (39.3, 64.0)]) > 1.5 * med([(32.3, 38.5), (80.4, 96.1)])
    assert "active speaker" in voa.read_json("guest.json")["method"]


def test_voa_real_creases_in_debug_and_closeups(voa: Job):
    cr = voa.read_json("creases.json")
    assert cr["framesWithTwoOrMore"] >= 0.5 * cr["framesScanned"] > 0
    mp4 = voa.debug_dir / "s09_creases.mp4"
    assert mp4.exists() and mp4.stat().st_size > 50_000
    cu = voa.read_json("closeups.json")["closeUps"]
    brow = [c for c in cu if c["overlay"]["kind"] == "creases"]
    for c in brow:
        f = int(round(c["freezeS"] * voa.read_json("ingest.json")["fps"]))
        measured = cr["frames"].get(str(f)) or []
        if len(measured) >= 2:  # drawn from the ridge filter, not the brow-offset fallback
            got = sorted(np.asarray(p)[:, 1].mean() for p in c["overlay"]["polylines"])
            want = sorted(np.asarray(p)[:, 1].mean() for p in measured)
            assert np.allclose(got, want, atol=0.2)


def test_voa_interpolated_lead_in_ends_on_the_real_freeze_frame(voa: Job):
    """Phase 8: every close-up gets an interpolated lead-in in the bundle; its last frame is the real
    freeze frame (JPEG noise only), its frames move, and the detail layer fades back to plain scaling."""
    import cv2

    from scope.schema import Analysis

    a = Analysis.model_validate_json(voa.path("analysis.json").read_text(encoding="utf-8"))
    out = REPO_ROOT / "out" / voa.clip_id
    fps = a.source.fps
    assert a.close_ups and all(c.slow_clip is not None for c in a.close_ups)
    for c in a.close_ups:
        sc = c.slow_clip
        assert sc is not None and sc.detail is not None and sc.detail_box is not None
        n = len(sc.frames)
        assert sc.step_s == pytest.approx(c.slow_rate / fps)  # one frame per output frame at the source rate
        assert sc.t0_s <= c.at_s + 1e-6
        assert sc.t0_s + (n - 1) * sc.step_s == pytest.approx(c.freeze_s, abs=1e-4)
        imgs = [cv2.imread(str(out / f)) for f in sc.frames]
        assert all(im is not None and im.shape == (a.source.height, a.source.width, 3) for im in imgs)
        freeze = cv2.imread(str(out / c.freeze_image)).astype(float)
        assert np.abs(imgs[-1].astype(float) - freeze).mean() < 1.5, "last lead-in frame is not the freeze frame"
        diffs = [np.abs(imgs[i + 1].astype(float) - imgs[i]).mean() for i in range(n - 1)]
        assert max(diffs) > 0.05  # it moves
        side = sc.detail_box[2]
        last = cv2.imread(str(out / sc.detail[-1])).astype(float)
        bx, by = int(sc.detail_box[0]), int(sc.detail_box[1])
        plain = cv2.resize(imgs[-1][by:by + int(side), bx:bx + int(side)], last.shape[1::-1],
                           interpolation=cv2.INTER_LANCZOS4).astype(float)
        assert last.shape[0] == int(side) * voa.cfg.slowmo.detail_scale
        assert np.abs(last - plain).mean() < 2.0, "detail layer did not fade back to the real frame"
    assert (voa.debug_dir / "s14b_slowmo.png").exists()

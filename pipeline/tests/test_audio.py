"""Phase 1: ingest, transcript helpers, diarization logic and audio features."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from scope.config import load_config
from scope.fixtures import GEOM, geometry_frame, tone, write_geometry_clip
from scope.job import Job, run_stages
from scope.stages import s01_ingest, s06_audio
from scope.stages.s03_transcript import fill_missing_times
from scope.stages.s05_diarize import (
    Turn,
    assign_words,
    fallback_turns,
    merge_turns,
    overlap_intervals,
    pick_guest,
    snap_turns,
)
from scope.stages.s06_audio import (
    auto_range,
    level_dbfs,
    praat_pitch,
    quiet_intervals,
    remove_octave_jumps,
    speaking_rate,
    subtract,
)
from scope.text import syllables, tag_phrases

SR = 16000
HOP = 0.01


def w(text, s, e, syl=1):
    return {"text": text, "startS": s, "endS": e, "syllables": syl}


# ---------------------------------------------------------------------------- pitch


@pytest.mark.parametrize("kind", ["sine", "pulse"])
def test_150hz_tone_reads_within_half_a_hertz(kind):
    """Phase 1 'Done when': a synthetic 150 Hz tone reads within ±0.5 Hz."""
    x = tone(150.0, 3.0, SR, kind)
    f0 = praat_pitch(x, SR, HOP, 300, 75, 300)
    voiced = f0[~np.isnan(f0)]
    assert voiced.size > 250
    assert abs(float(np.median(voiced)) - 150.0) <= 0.5
    assert np.all(np.abs(voiced - 150.0) <= 0.5)


@pytest.mark.parametrize("f0", [95.0, 220.0])
def test_auto_range_tracks_low_and_high_voices(f0):
    cfg = load_config().audio
    x = tone(f0, 2.0, SR, "pulse")
    first = praat_pitch(x, SR, HOP, 200, *cfg.first_pass_range_hz)
    lo, hi = auto_range(first[~np.isnan(first)], cfg)
    assert lo < f0 < hi
    second = praat_pitch(x, SR, HOP, 200, lo, hi)
    assert abs(float(np.nanmedian(second)) - f0) <= 0.5


def test_auto_range_keeps_the_reels_221hz_peak():
    cfg = load_config().audio
    rng = np.random.default_rng(1)
    values = rng.normal(119, 12, 3000)
    _, hi = auto_range(values, cfg)
    assert hi > 221, "a 1.5x ceiling would have clipped the reel's peak"


def test_octave_jumps_removed_but_real_peaks_kept():
    f0 = np.full(200, 120.0)
    f0[50] = 240.0  # isolated octave error
    f0[51] = 60.0
    t = np.arange(200)
    f0 += 100 * np.exp(-0.5 * ((t - 150) / 8.0) ** 2)  # a real, smooth rise to ~220 Hz
    out, dropped = remove_octave_jumps(f0, 1.8, 15)
    assert np.isnan(out[50]) and np.isnan(out[51]) and dropped == 2
    assert out[150] == pytest.approx(220.0, abs=0.5)


def test_doubled_frames_at_voicing_onset_are_dropped():
    """Praat often doubles the first frames of a voiced run (seen on the VOA clip: 225-252 Hz, then 131)."""
    f0 = np.full(120, np.nan)
    f0[20:24] = [225.0, 233.0, 238.0, 252.0]  # doubled onset, no voiced frames before it
    f0[24:60] = np.linspace(131, 142, 36)  # the real contour
    f0[80:110] = 120 + np.linspace(0, 60, 30)  # a real, smooth rise to 180 Hz: kept
    out, dropped = remove_octave_jumps(f0, 1.8, 15, step_ratio=1.5)
    assert np.all(np.isnan(out[20:24])) and dropped == 4
    assert not np.any(np.isnan(out[24:60])) and not np.any(np.isnan(out[80:110]))


# ---------------------------------------------------------------------------- level and pauses


def test_level_reads_the_tone_rms():
    x = tone(150.0, 2.0, SR, "pulse", dbfs_rms=-20.0)
    lv = level_dbfs(x, SR, HOP, 0.05, 200)
    assert float(np.median(lv[10:190])) == pytest.approx(-20.0, abs=0.3)
    assert level_dbfs(np.zeros(SR), SR, HOP, 0.05, 100).max() == -100.0


def test_quiet_intervals_respect_threshold_and_minimum_length():
    lv = np.full(600, -20.0)
    lv[200:260] = -60  # 0.6 s -> counts
    lv[400:420] = -60  # 0.2 s -> too short
    lv[500:525] = -60  # exactly 0.25 s -> counts
    assert quiet_intervals(lv, HOP, -40, 0.25) == [(2.0, 2.6), (5.0, 5.25)]


def test_subtract_removes_overlap_holes():
    assert subtract([(0, 10)], [(2, 3), (5, 6)]) == [(0, 2), (3, 5), (6, 10)]
    assert subtract([(0, 1)], [(0, 1)]) == []


# ---------------------------------------------------------------------------- words


def test_syllables_and_phrases():
    assert [syllables(x) for x in ["Look,", "government", "oversight", "technology.", "merge", "Maybe…"]] == [
        1, 3, 3, 4, 1, 2]
    assert tag_phrases(["Look,", "I", "mean,", "you"], ["i mean"]) == [False, True, True, False]
    assert tag_phrases(["um,", "so"], ["um"]) == [True, False]


def test_untimed_words_are_spread_across_their_gap():
    words = [w("a", 1.0, 1.2), {"text": "20", "startS": None, "endS": None},
             {"text": "%", "startS": None, "endS": None}, w("b", 2.2, 2.4)]
    out = fill_missing_times(words, 10.0)
    assert [(x["startS"], x["endS"]) for x in out[1:3]] == [(1.2, pytest.approx(1.7)), (pytest.approx(1.7), 2.2)]
    assert out[1]["aligned"] is False


def test_speaking_rate():
    words = [w(str(i), 1 + i * 0.2, 1.1 + i * 0.2) for i in range(10)]  # 10 syllables in 2 s
    r = speaking_rate(words, [True] * 10, 400, HOP, 2.0)
    assert r[200] == pytest.approx(5.0)
    assert speaking_rate(words, [False] * 10, 400, HOP, 2.0).max() == 0


# ---------------------------------------------------------------------------- turns


def test_turn_snaps_outward_so_the_first_syllable_is_not_cut():
    """Phase 1 'Done when': the first syllable of each turn is not cut."""
    words = [w("Look,", 1.00, 1.30), w("I", 1.35, 1.45), w("mean", 1.50, 1.80)]
    turns = [Turn("GUEST", 1.12, 1.70)]  # diarization starts mid-"Look" and ends mid-"mean"
    owner = assign_words(words, turns, tolerance=0.5)
    snapped = snap_turns(turns, words, owner)
    assert snapped[0].start == 1.00 and snapped[0].end == 1.80


def test_word_just_outside_a_turn_joins_it_within_tolerance():
    words = [w("So", 0.60, 0.85), w("yes", 1.00, 1.30)]
    turns = [Turn("GUEST", 1.0, 2.0)]
    owner = assign_words(words, turns, tolerance=0.5)
    assert owner == [0, 0]
    assert snap_turns(turns, words, owner)[0].start == 0.60
    assert assign_words([w("far", 0.0, 0.2)], turns, tolerance=0.5) == [None]


def test_words_go_to_the_speaker_with_most_overlap():
    words = [w("question", 0.0, 0.9), w("answer", 1.05, 1.5)]
    turns = [Turn("HOST", 0.0, 1.1), Turn("GUEST", 1.0, 3.0)]
    owner = assign_words(words, turns, 0.5)
    assert [turns[i].speaker for i in owner] == ["HOST", "GUEST"]
    snapped = snap_turns(turns, words, owner)
    assert snapped[0].end == 1.1, "a turn never shrinks"


def test_merge_and_overlap():
    turns = [Turn("A", 0, 1), Turn("A", 1.2, 2), Turn("B", 1.8, 3), Turn("A", 3.1, 4)]
    merged = merge_turns(turns, gap=0.3)
    assert [(t.speaker, t.start, t.end) for t in merged] == [("A", 0, 2), ("B", 1.8, 3), ("A", 3.1, 4)]
    assert overlap_intervals(turns) == [(1.8, 2)]


def test_fallback_and_guest_pick():
    words = [w("a", 0, 0.5), w("b", 0.6, 1.0), w("c", 3.0, 3.5)]
    turns = fallback_turns(words, gap=1.5)
    assert [(t.start, t.end) for t in turns] == [(0, 1.0), (3.0, 3.5)]
    guest, totals = pick_guest([Turn("A", 0, 1), Turn("B", 1, 5)], None)
    assert guest == "B" and totals == {"A": 1, "B": 4}
    assert pick_guest([Turn("A", 0, 1), Turn("B", 1, 5)], "A")[0] == "A"
    with pytest.raises(ValueError):
        pick_guest([Turn("A", 0, 1)], "Z")


# ---------------------------------------------------------------------------- ingest + s06 on a clip


def _job(tmp: Path, clip: Path) -> Job:
    cfg = load_config()
    paths = cfg.paths.model_copy(update={"cache": tmp / "cache", "debug": tmp / "debug"})
    cfg = cfg.model_copy(update={"paths": paths})
    return Job(clip=clip, cfg=cfg, question="Test?", debug=True, log=lambda _m: None)


@pytest.fixture(scope="module")
def geom_clip(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("geom") / "geometry_clip.mp4"
    write_geometry_clip(p)
    return p


def test_ingest_remuxes_a_cfr_h264_clip(tmp_path, geom_clip):
    job = _job(tmp_path, geom_clip)
    s01_ingest.run(job)
    info = job.read_json("ingest.json")
    assert info["videoMode"] == "remux" and info["audioMode"] == "copy"
    assert info["numFrames"] == GEOM["fps"] * GEOM["duration_s"]
    assert info["fps"] == pytest.approx(30.0)
    x, sr = sf.read(job.path("audio16k.wav"))
    assert sr == 16000
    assert x.size / sr == pytest.approx(GEOM["duration_s"], abs=0.05)


def _write_vfr_clip(path: Path) -> None:
    """30 fps nominal, but every 7th frame interval is doubled (a dropped frame)."""
    with av.open(str(path), "w", format="mp4") as c:
        vs = c.add_stream("libx264", rate=30)
        vs.codec_context.width, vs.codec_context.height, vs.codec_context.pix_fmt = 320, 180, "yuv420p"
        vs.codec_context.time_base = Fraction(1, 30000)
        aus = c.add_stream("aac", rate=48000)
        aus.codec_context.layout = "mono"
        pts = 0
        for i in range(90):
            img, _ = geometry_frame(i)
            vf = av.VideoFrame.from_ndarray(img[::2, ::2].copy(), format="rgb24")
            vf.pts, vf.time_base = pts, Fraction(1, 30000)
            pts += 2000 if i % 7 == 6 else 1000
            for p in vs.encode(vf):
                c.mux(p)
        for p in vs.encode():
            c.mux(p)
        audio = tone(150.0, pts / 30000, 48000, "pulse")
        for k in range(0, audio.size, 1024):
            af = av.AudioFrame.from_ndarray(audio[k : k + 1024].reshape(1, -1), format="fltp", layout="mono")
            af.sample_rate, af.pts, af.time_base = 48000, k, Fraction(1, 48000)
            for p in aus.encode(af):
                c.mux(p)
        for p in aus.encode():
            c.mux(p)


def test_ingest_reencodes_a_vfr_clip_to_cfr(tmp_path):
    src = tmp_path / "vfr.mp4"
    _write_vfr_clip(src)
    pts, rate = s01_ingest.packet_times(src)
    assert not s01_ingest.is_constant_frame_rate(pts, 30.0)
    job = _job(tmp_path, src)
    s01_ingest.run(job)
    info = job.read_json("ingest.json")
    assert info["videoMode"] == "encode" and not info["sourceConstantFrameRate"]
    wpts, _ = s01_ingest.packet_times(job.path("working.mp4"))
    assert s01_ingest.is_constant_frame_rate(wpts, info["fps"])
    assert info["fps"] == pytest.approx(30.0, abs=0.01)


def test_s06_on_the_geometry_clip(tmp_path, geom_clip):
    """End to end s01 + s06 with a known one-speaker transcript: pitch, baseline, pauses, display channels."""
    job = _job(tmp_path, geom_clip)
    s01_ingest.run(job)
    job.write_json("transcript.json", {"backend": "test", "language": "en", "words": [
        {**w("one", 0.2, 1.8, 1), "aligned": True, "isHedge": False, "isDisfluency": False},
        {**w("two", 2.7, 3.9, 1), "aligned": True, "isHedge": False, "isDisfluency": False},
    ]})
    job.write_json("guest.json", {
        "backend": "test", "turns": [{"speakerId": "G", "startS": 0.0, "endS": 6.0}], "overlaps": [],
        "guestSpeakerId": "G", "wordSpeakers": ["G", "G"],
    })
    s06_audio.run(job)
    a = job.read_json("audio.json")
    assert a["baselineHz"] == pytest.approx(150.0, abs=0.5)
    assert a["n"] == 600 and len(a["f0Hz"]) == 600
    assert len(a["quietIntervals"]) == 1, "only the 0.6 s silence counts, not the 0.2 s one"
    q = a["quietIntervals"][0]
    # A/V alignment: the silence is at 2.0-2.6 s of the clip; allow for the 50 ms RMS window.
    assert q["startS"] == pytest.approx(2.0, abs=0.04) and q["endS"] == pytest.approx(2.6, abs=0.04)
    assert a["wordPeakF0Hz"][0] == pytest.approx(150.0, abs=1.0)
    d = np.load(job.path("audio_display.npz"))
    assert d["disp_pitch_hz"].shape == (180,)
    assert np.nanmedian(d["disp_pitch_hz"]) == pytest.approx(150.0, abs=0.5)
    assert np.isnan(d["disp_pitch_hz"][int(2.3 * 30)]), "silence shows as unvoiced"
    assert (job.debug_dir / "s06_audio_overview.png").exists()
    assert (job.debug_dir / "s06_audio_p01.png").exists()


def test_stage_cache_and_invalidation(tmp_path, geom_clip):
    job = _job(tmp_path, geom_clip)
    calls = []

    def fake(j):
        calls.append(1)
        j.write_json("x.json", {})
        return {}

    from scope.job import Stage

    st = Stage("s99_test", fake, ["x.json"], ["audio"])
    run_stages(job, [st])
    run_stages(job, [st])
    assert len(calls) == 1, "second run is cached"
    cfg2 = job.cfg.model_copy(update={"audio": job.cfg.audio.model_copy(update={"quiet_dbfs": -45.0})})
    job2 = Job(clip=job.clip, cfg=cfg2, debug=False, log=lambda _m: None)
    run_stages(job2, [st])
    assert len(calls) == 2, "a changed threshold reruns the stage"
    assert json.loads(job.path("s99_test.done.json").read_text())["fingerprint"]


def test_downstream_reruns_after_a_stale_upstream_is_rerun(tmp_path, geom_clip):
    """--only on a downstream stage while its upstream is stale must not mark it cached for later."""
    from scope.job import Stage

    job = _job(tmp_path, geom_clip)
    calls: list[str] = []

    def up(j):
        calls.append("up")
        j.write_json("up.json", {})
        return {}

    def down(j):
        calls.append("down")
        j.write_json("down.json", {})
        return {}

    stages = [Stage("s98_up", up, ["up.json"], ["audio"]), Stage("s99_down", down, ["down.json"], [], ["s98_up"])]
    run_stages(job, stages)
    cfg2 = job.cfg.model_copy(update={"audio": job.cfg.audio.model_copy(update={"quiet_dbfs": -45.0})})
    job2 = Job(clip=job.clip, cfg=cfg2, debug=False, log=lambda _m: None)
    run_stages(job2, stages, only=["s99_down"])  # upstream stale: downstream reruns on the old upstream
    run_stages(job2, stages)  # upstream now reruns, so downstream must too
    assert calls == ["up", "down", "down", "up", "down"]


def test_forced_rerun_invalidates_downstream(tmp_path, geom_clip):
    from scope.job import Stage

    job = _job(tmp_path, geom_clip)
    calls: list[str] = []

    def mk(name, out):
        def f(j):
            calls.append(name)
            j.write_json(out, {})
            return {}
        return f

    stages = [Stage("s98_up", mk("up", "up.json"), ["up.json"], ["audio"]),
              Stage("s99_down", mk("down", "down.json"), ["down.json"], [], ["s98_up"])]
    run_stages(job, stages)
    run_stages(job, stages)
    run_stages(job, stages, force={"s98_up"})
    assert calls == ["up", "down", "up", "down"]


def test_short_octave_island_after_a_word_is_dropped():
    from scope.stages.s06_audio import drop_islands

    f0 = np.full(120, np.nan)
    f0[20:33] = 110.0  # the word, voiced
    f0[43:46] = [225.0, 224.0, 216.0]  # 30 ms island after a gap, an octave up
    f0[80:90] = 150.0  # a real rise elsewhere, long enough to keep
    out, n = drop_islands(f0, 6, 30, 1.5)
    assert n == 3 and np.isnan(out[43:46]).all()
    assert np.allclose(out[20:33], 110.0) and np.allclose(out[80:90], 150.0)


# ---- alternative pitch trackers ----

@pytest.mark.parametrize("tracker", ["pyin", "swiftf0"])
@pytest.mark.parametrize("kind", ["sine", "pulse"])
def test_alternative_trackers_read_the_150hz_tone(tracker, kind):
    pytest.importorskip("librosa" if tracker == "pyin" else "swift_f0")
    from scope.stages.s06_audio import track_pitch

    x = tone(150.0, 3.0, SR, kind)
    if tracker == "swiftf0" and kind == "sine":
        # SwiftF0 learned voices: it reads a harmonic-less sine's pitch right but scores it unvoiced (0.44 < 0.5)
        from swift_f0 import SwiftF0

        r = SwiftF0().detect(x, SR, fmin=75, fmax=300)
        assert abs(float(np.median(r.pitch_hz)) - 150.0) <= 1.0
        assert float(np.median(r.confidence)) < 0.5
        return
    f0 = track_pitch(tracker, x, SR, HOP, 300, 75, 300)
    voiced = f0[~np.isnan(f0)]
    assert voiced.size > 200
    assert abs(float(np.median(voiced)) - 150.0) <= 1.0


VOA_CACHE = Path(__file__).resolve().parents[2] / "cache" / "28965772b6af2cb6"


@pytest.mark.skipif(not (VOA_CACHE / "audio.json").exists(), reason="analyse the VOA clip first")
@pytest.mark.parametrize("tracker", ["pyin", "swiftf0"])
def test_alternative_trackers_agree_with_praat_on_the_real_guest(tracker):
    """On 60 s of the real VOA guest's answer, inside the regions s06 uses: same median within 3 %, and where both
    trackers hear voice, at least 85 % of frames within 10 % of Praat."""
    pytest.importorskip("librosa" if tracker == "pyin" else "swift_f0")
    from scope.stages.s06_audio import grid_len, region_mask, track_pitch

    audio = json.loads((VOA_CACHE / "audio.json").read_text(encoding="utf-8"))
    x, sr = sf.read(VOA_CACHE / "audio16k.wav", dtype="float32")
    x = x[: 60 * sr]
    n = grid_len(60.0, HOP)
    regions = [(r["startS"], min(r["endS"], 60.0)) for r in audio["guestRegions"] if r["startS"] < 60.0]
    mask = region_mask(n, HOP, regions)
    lo, hi = audio["pitchFloorHz"], audio["pitchCeilingHz"]
    ref = track_pitch("parselmouth", x, sr, HOP, n, lo, hi)
    alt = track_pitch(tracker, x, sr, HOP, n, lo, hi)
    ref[~mask] = np.nan
    alt[~mask] = np.nan
    both = ~np.isnan(ref) & ~np.isnan(alt)
    assert both.sum() > 1000
    assert abs(np.nanmedian(alt) / np.nanmedian(ref) - 1) < 0.03
    assert np.mean(np.abs(alt[both] / ref[both] - 1) < 0.10) >= 0.85

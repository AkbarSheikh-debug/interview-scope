"""scope.quality: the helpers behind the transparency extras (uncertainty, base rates)."""

from __future__ import annotations

import numpy as np
import pytest

from scope import quality as q
from scope.config import load_config
from scope.stages.s06b_quality import crosscheck_tracker


def test_extras_are_off_by_default():
    tc = load_config().transparency
    assert not (tc.show_uncertainty or tc.show_base_rates or tc.show_about_screen)


def test_mad_sd_matches_gaussian_sd_and_ignores_outliers():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 2.0, 20000)
    assert q.mad_sd(x) == pytest.approx(2.0, rel=0.03)
    x[:500] = 1e6  # 2.5 % wild values barely move it
    assert q.mad_sd(x) == pytest.approx(2.0, rel=0.08)
    assert np.isnan(q.mad_sd(np.array([1.0, np.nan])))


def test_local_spread_recovers_noise_and_respects_gaps_and_cuts():
    rng = np.random.default_rng(2)
    n = 3000
    smooth = 10 * np.sin(np.linspace(0, 6, n))
    x = smooth + rng.normal(0, 0.5, n)
    out = q.local_spread(x, smooth, half=15, cuts=None)
    assert np.nanmedian(out) == pytest.approx(0.5, rel=0.12)
    x[1000:1010] = np.nan
    out = q.local_spread(x, smooth, half=15, cuts=[2000])
    assert np.isnan(out[1000:1010]).all()
    assert np.isfinite(out[995]) and np.isfinite(out[2000])
    # a window never reaches across the cut: a noisy half after the cut does not widen the clean half before it
    y = smooth.copy()
    y[2000:] += rng.normal(0, 5.0, n - 2000)
    out = q.local_spread(y, smooth, half=15, cuts=[2000])
    assert np.nanmax(out[:2000]) == 0.0
    assert np.nanmedian(out[2000:]) > 3


def test_local_abs_diff_uses_fallback_when_window_is_thin():
    a = np.array([100.0] * 50 + [np.nan] * 50)
    b = a + 2.0
    out = q.local_abs_diff(a, b, np.array([10, 90]), half=5, min_samples=5, fallback=7.0)
    assert out[0] == pytest.approx(2.0)
    assert out[1] == pytest.approx(7.0)


def test_agreement_counts_close_frames_and_gross_errors():
    a = np.full(1000, 120.0)
    b = a * 1.05
    b[:100] = 240.0  # octave errors on 10 %
    b[100:150] = np.nan
    r = q.agreement(a, b, within_pct=10)
    assert r["jointFrames"] == 950
    assert r["agreePct"] == pytest.approx(850 / 950 * 100, abs=0.1)
    assert r["grossErrorPct"] == pytest.approx(100 / 950 * 100, abs=0.1)
    assert r["medianAbsDiff"] == pytest.approx(6.0)
    assert q.agreement(a, np.full(1000, np.nan), 10)["agreePct"] is None


def test_block_bootstrap_is_seeded_and_brackets_the_median():
    rng = np.random.default_rng(3)
    x = 128 + np.cumsum(rng.normal(0, 0.3, 4000)) * 0.1 + rng.normal(0, 8, 4000)
    lo, hi = q.baseline_ci(x, block=200, samples=300, ci=0.95)
    assert lo < float(np.median(x)) < hi
    assert hi - lo < 5
    assert q.baseline_ci(x, 200, 300, 0.95) == (lo, hi)  # same seed, same interval
    assert q.block_bootstrap(np.array([np.nan]), np.median, 5, 10) == []


def test_zscore_range_brackets_the_score():
    rng = np.random.default_rng(4)
    z = rng.normal(0, 1, 6000)
    z = (z - np.median(z)) / np.std(z)
    lo, hi = q.zscore_range(z, 4.0, block=60, samples=300, ci=0.95)
    assert lo < 4.0 < hi
    assert hi - lo < 0.6


def test_guest_minutes_merges_overlapping_turns_and_rates():
    turns = [{"startS": 0, "endS": 30}, {"startS": 20, "endS": 60}, {"startS": 90, "endS": 120}]
    assert q.guest_minutes(turns) == pytest.approx(1.5)
    assert q.per_minute(3, 1.5) == 2.0
    assert q.per_minute(3, 0) is None


def test_crosscheck_tracker_is_independent_of_the_primary():
    assert crosscheck_tracker("parselmouth", "auto") == "pyin"
    assert crosscheck_tracker("pyin", "auto") == "parselmouth"
    assert crosscheck_tracker("swiftf0", "auto") == "pyin"
    assert crosscheck_tracker("parselmouth", "swiftf0") == "swiftf0"


def test_a_silence_across_a_shot_cut_is_an_edit_not_a_pause():
    from scope.stages.s11_candidates import detect_pauses

    words = [{"text": w, "startS": s, "endS": s + 0.3} for w, s in (("so", 1.0), ("then", 3.0), ("yes", 20.0))]
    quiet = [{"startS": 1.3, "endS": 3.0}, {"startS": 3.3, "endS": 20.0}]
    runs = [[0, 1, 2]]
    assert len(detect_pauses(quiet, words, runs, 0.5)) == 2
    kept = detect_pauses(quiet, words, runs, 0.5, cuts_s=[8.0, 15.0])  # a question card between answers
    assert [c.metrics["pauseS"] for c in kept] == [1.7]

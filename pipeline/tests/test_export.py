"""Phase 6 export: the audio track follows the edit list sample-exactly, slow motion gets a quiet whoosh (or a
pitch-kept stretch), the sync measurement is sound, and (slow) the real rendered MP4s are in sync."""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from scope import REPO_ROOT
from scope.config import load_config
from scope.export import atempo_chain, best_lag, build_audio, edit_info, frame_pattern, whoosh
from scope.media import find_ffmpeg

SR = 8000
SEGS = [
    {"mode": "LIVE", "out0": 0.0, "out1": 2.0, "src0": 0.0, "src1": 2.0, "rate": 1, "closeUp": None},
    {"mode": "SLOWING", "out0": 2.0, "out1": 4.0, "src0": 2.0, "src1": 2.25, "rate": 0.125, "closeUp": 1},
    {"mode": "FREEZE", "out0": 4.0, "out1": 9.0, "src0": 2.25, "src1": 2.25, "rate": 0, "closeUp": 1},
    {"mode": "RESUME", "out0": 9.0, "out1": 9.4, "src0": 2.25, "src1": 2.45, "rate": 0.5, "closeUp": 1},
    {"mode": "LIVE", "out0": 9.4, "out1": 12.0, "src0": 2.45, "src1": 5.05, "rate": 1, "closeUp": None},
    {"mode": "FINAL", "out0": 12.0, "out1": 18.3, "src0": 5.05, "src1": 5.05, "rate": 0, "closeUp": None},
]


def _source(seconds: float = 6.0) -> np.ndarray:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((int(seconds * SR), 2)).astype(np.float32) * 0.1
    return x


def test_live_sections_are_the_source_samples_at_the_mapped_times():
    cfg = load_config()
    src = _source()
    out = build_audio(SEGS, 18.3, src, SR, cfg)
    assert out.shape == (int(round(18.3 * SR)), 2)
    fade = int(round(cfg.export.audio_fade_s * SR))
    # first live section, inside its fades
    np.testing.assert_array_equal(out[fade + 1:2 * SR - fade - 1], src[fade + 1:2 * SR - fade - 1])
    # second live section starts at output 9.4 s with source 2.45 s
    i0, j0 = int(round(9.4 * SR)), int(round(2.45 * SR))
    n = int(round(12.0 * SR)) - i0
    np.testing.assert_array_equal(out[i0 + fade + 1:i0 + n - fade - 1], src[j0 + fade + 1:j0 + n - fade - 1])
    # freeze, resume and final are silent
    assert not out[int(4.0 * SR):int(9.4 * SR)].any()
    assert not out[int(12.0 * SR):].any()


def test_cuts_fade_and_slow_motion_whooshes_quietly():
    cfg = load_config()
    out = build_audio(SEGS, 18.3, _source(), SR, cfg)
    i0 = int(round(9.4 * SR))
    assert abs(out[i0]).max() == 0.0  # the fade starts from silence: no click
    slow = out[int(2.0 * SR):int(4.0 * SR)]
    peak = 20 * np.log10(np.abs(slow).max())
    assert peak == pytest.approx(cfg.export.whoosh_dbfs, abs=0.01)
    m = int(round(min(2.0, cfg.export.whoosh_s) * SR))
    assert not slow[m:].any()  # the whoosh lasts whoosh_s, then the slow motion is silent
    assert abs(slow[0]).max() < 1e-3 and abs(slow[m - 1]).max() < 1e-3  # swells in and out


def test_whoosh_is_deterministic():
    np.testing.assert_array_equal(whoosh(4000, SR, -26.0, seed=3), whoosh(4000, SR, -26.0, seed=3))


def test_atempo_chain_reaches_slow_rates_in_legal_steps():
    for rate in (0.125, 0.25, 0.5, 0.3, 0.9):
        chain = atempo_chain(rate)
        assert all(0.5 - 1e-9 <= f <= 2.0 for f in chain)
        assert np.prod(chain) == pytest.approx(rate)


@pytest.mark.skipif(find_ffmpeg() is None, reason="needs ffmpeg")
def test_stretch_mode_keeps_the_section_length():
    cfg = load_config()
    cfg = cfg.model_copy(update={"export": cfg.export.model_copy(update={"slowmo_audio": "stretch"})})
    t = np.arange(int(6 * SR)) / SR
    tone = np.stack([np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32) * 0.3
    out = build_audio(SEGS, 18.3, tone, SR, cfg, find_ffmpeg())
    slow = out[int(2.0 * SR):int(4.0 * SR), 0]
    assert np.abs(slow[SR // 4:-SR // 4]).max() > 0.2  # 0.25 s of source fills the 2 s section
    # pitch kept: zero crossings of the stretched tone still ~220 Hz
    mid = slow[SR // 2:SR // 2 + SR // 2]
    crossings = np.sum(np.diff(np.signbit(mid)) != 0) / 2 / 0.5
    assert crossings == pytest.approx(220, rel=0.05)


def test_best_lag_finds_the_offset_where_raw_correlation_fails():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(SR + 800).astype(np.float32) * 0.05
    y[:300] *= 20  # a loud burst early in the search window lures raw correlation away from the true offset
    x = y[400:400 + SR].copy()
    assert best_lag(x, y) == 400


def test_frame_pattern(tmp_path):
    for k in (120, 121, 122):
        (tmp_path / f"element-{k:04d}.jpeg").write_bytes(b"x")
    pattern, first, count = frame_pattern(tmp_path)
    assert pattern.endswith("element-%04d.jpeg") and first == 120 and count == 3
    (tmp_path / "element-0124.jpeg").write_bytes(b"x")
    with pytest.raises(RuntimeError):
        frame_pattern(tmp_path)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_edit_info_comes_from_the_players_typescript():
    info = edit_info(REPO_ROOT / "fixtures" / "reel")
    assert info["segments"][0]["mode"] == "LIVE" and info["segments"][-1]["mode"] == "FINAL"
    a = json.loads((REPO_ROOT / "fixtures" / "reel" / "analysis.json").read_text(encoding="utf-8"))
    assert info["total"] == pytest.approx(info["segments"][-1]["out1"])
    assert sum(1 for s in info["segments"] if s["mode"] == "FREEZE") == len(a["closeUps"])
    st = info["layouts"]["wide"]["stage"]
    m = load_config().export.safe_margin_px
    assert info["layouts"]["wide"]["width"] == 1920 and info["layouts"]["vertical"]["height"] == 1920
    assert st["x"] > 0 and st["y"] > 0 and info["layouts"]["vertical"]["stage"]["x"] >= m


REAL = REPO_ROOT / "out" / "28965772b6af2cb6"


@pytest.mark.skipif(not os.environ.get("SCOPE_SLOW"), reason="set SCOPE_SLOW=1")
@pytest.mark.skipif(not (REAL / "wide.mp4").exists(), reason="run `uv run scope render` on the VOA clip first")
@pytest.mark.parametrize("layout", ["wide", "vertical"])
def test_real_render_is_in_sync(layout):
    from scope.export import check_sync

    cfg = load_config()
    info = edit_info(REAL)
    rep = check_sync(find_ffmpeg(), REAL / f"{layout}.mp4", REAL, info, layout, cfg)
    assert rep["ok"], rep
    assert rep["videoS"] == pytest.approx(info["total"], abs=2 / rep["fps"])

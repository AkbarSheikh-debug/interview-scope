"""Phase 8: interpolated slow-motion lead-in (display only). Grid maths, and the tools on real VOA frames."""

from __future__ import annotations

import numpy as np
import pytest

from scope.assets import TOOLS
from scope.fixtures import REAL_DIR
from scope.stages.s14b_slowmo import detail_box, edge_feather, fade_weights, lead_in_grid

REAL_CLIP = REAL_DIR / "voa_rudiger_part2.webm"

TOOLS_READY = all((t.dir / dst).exists() for t in TOOLS.values() for dst in t.members.values())


@pytest.mark.parametrize("rate", [0.125, 0.25, 0.5])
def test_grid_ends_on_the_freeze_frame(rate):
    """Default out fps = source fps: the step divides the span, so the last frame is the real freeze frame and the
    first is the last real frame at or before atS."""
    fps = 25.0
    freeze = 3208 / fps
    at = freeze - 0.25
    a, F, n_out, step, keep = lead_in_grid(at, freeze, fps, rate, fps)
    assert F == 3208 and a == 3201
    assert step == pytest.approx(rate)
    assert a + (keep - 1) * step == pytest.approx(F)
    assert keep == round((F - a) / rate) + 1


def test_grid_never_runs_past_the_freeze_frame():
    """A frame rate the step does not divide: the last frame stays within one step before the freeze."""
    fps, freeze = 25.0, 128.6
    a, F, n_out, step, keep = lead_in_grid(freeze - 0.25, freeze, fps, 0.125, 30.0)
    last = a + (keep - 1) * step
    assert last <= F + 1e-9
    assert F - last < step
    assert n_out >= keep


def test_detail_box_is_a_square_inside_the_frame():
    x, y, s = detail_box([1177, 208, 640, 360], 1.25, 1920, 1080)
    assert s == 800 and 0 <= x <= 1920 - s and 0 <= y <= 1080 - s
    assert x <= 1177 and x + s >= 1177 + 640  # covers the crop
    x, y, s = detail_box([1700, 900, 640, 360], 1.25, 1920, 1080)  # near the corner: shifted inside
    assert x + s <= 1920 and y + s <= 1080


def test_detail_layer_fades_out_before_the_freeze():
    w = fade_weights(20, 8)
    assert w[0] == 1.0 and w[-1] == 0.0
    assert np.all(np.diff(w) <= 0)
    assert np.count_nonzero(w < 1) == 8
    assert np.all(fade_weights(5, 0) == 1.0)


def test_detail_layer_is_feathered_to_the_plain_frame_at_its_edges():
    w = edge_feather(200, 0.15)
    assert w[0].max() == 0 and w[:, 0].max() == 0 and w[-1].max() == 0 and w[:, -1].max() == 0
    assert w[100, 100] == 1.0 and w[30:170, 30:170].min() == 1.0
    assert np.all(np.diff(w[100, :100]) >= 0)


@pytest.mark.skipif(not (REAL_CLIP.exists() and TOOLS_READY), reason="needs the VOA clip and models/bin tools")
def test_rife_keeps_real_frames_and_fills_between(tmp_path):
    """On three real VOA frames, 4x: outputs at whole positions are the inputs unchanged; the ones between differ
    from both neighbours and sit between them (closer to the blend than to either end)."""
    from scope.stages.s14b_slowmo import rife
    from scope.video import read_frames

    src = read_frames(str(REAL_CLIP), [3206, 3207, 3208], 25.0)
    ins = [src[i] for i in (3206, 3207, 3208)]
    out = rife(ins, 12, 0, tmp_path)  # step 0.25
    assert len(out) == 12
    for k, i in ((0, 0), (4, 1), (8, 2)):
        assert np.array_equal(out[k], ins[i]), f"output {k} is not input {i}"
    mid = out[2].astype(float)  # halfway between input 0 and 1
    d0 = np.abs(mid - ins[0]).mean()
    d1 = np.abs(mid - ins[1]).mean()
    assert d0 > 0.01 and d1 > 0.01
    assert np.abs(ins[0].astype(float) - ins[1]).mean() > max(d0, d1)


@pytest.mark.skipif(not TOOLS_READY, reason="needs models/bin tools")
def test_esrgan_scales_by_four(tmp_path):
    from scope.stages.s14b_slowmo import esrgan

    rng = np.random.default_rng(0)
    crop = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    (up,) = esrgan([crop], 64, 0, tmp_path)
    assert up.shape == (256, 256, 3)

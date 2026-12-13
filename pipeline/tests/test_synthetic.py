"""The synthetic test media must be exactly what it claims, or later phase tests prove nothing."""

import json
import math

import av
import numpy as np
import pytest

from scope.fixtures import GEOM, make_synthetic, tone
from scope.media import probe


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    make_synthetic(out)
    return out


@pytest.mark.parametrize("kind", ["sine", "pulse"])
def test_tone_fundamental_is_150_hz(kind):
    sr = 16000
    x = tone(150.0, 3.0, sr, kind)
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size), n=x.size * 8))
    freqs = np.fft.rfftfreq(x.size * 8, 1 / sr)
    band = (freqs > 60) & (freqs < 400)
    f_peak = freqs[band][np.argmax(spec[band])]
    assert abs(f_peak - 150.0) < 0.5
    assert 20 * math.log10(np.sqrt(np.mean(x**2))) == pytest.approx(-20.0, abs=0.1)


def test_geometry_clip_probes_correctly(synth):
    p = probe(synth / "geometry_clip.mp4")
    assert (p.width, p.height) == (GEOM["width"], GEOM["height"])
    assert p.fps == pytest.approx(GEOM["fps"], abs=0.01)
    assert p.duration_s == pytest.approx(GEOM["duration_s"], abs=0.1)
    assert p.audio_codec == "aac"


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(xs.mean()), float(ys.mean())


def test_geometry_clip_eye_line_matches_truth(synth):
    truth = json.loads((synth / "geometry_clip.truth.json").read_text(encoding="utf-8"))
    frames = truth["frames"]
    assert len(frames) == GEOM["fps"] * GEOM["duration_s"]
    checked = 0
    with av.open(str(synth / "geometry_clip.mp4")) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i % 15:
                continue
            img = frame.to_ndarray(format="rgb24").astype(int)
            r, g, b = img[..., 0], img[..., 1], img[..., 2]
            left = _centroid((r > 170) & (g < 90) & (b < 90))
            right = _centroid((b > 170) & (r < 90) & (g < 90))
            deg = math.degrees(math.atan2(right[1] - left[1], right[0] - left[0]))
            assert deg == pytest.approx(frames[i]["lens_tilt_deg"], abs=0.5), f"frame {i}"
            checked += 1
    assert checked == len(frames) // 15
    assert max(f["lens_tilt_deg"] for f in frames) == pytest.approx(24.7)


def test_geometry_clip_audio_silences(synth):
    with av.open(str(synth / "geometry_clip.mp4")) as c:
        sr = c.streams.audio[0].codec_context.sample_rate
        x = np.concatenate([f.to_ndarray().reshape(-1) for f in c.decode(audio=0)])

    def dbfs(a: float, b: float) -> float:
        seg = x[int(a * sr) : int(b * sr)]
        return 20 * math.log10(np.sqrt(np.mean(seg**2)) + 1e-12)

    assert dbfs(0.5, 1.5) == pytest.approx(-20.0, abs=1.5)
    assert dbfs(2.1, 2.5) < -40  # the 0.6 s silence (a quiet interval)
    assert dbfs(4.05, 4.15) < -40  # the 0.2 s silence (too short to count)
    truth = json.loads((synth / "geometry_clip.truth.json").read_text(encoding="utf-8"))
    assert truth["quiet_intervals_expected"] == [[2.0, 2.6]]

"""s06 audio features on a 10 ms grid (t_i = i * hop, t = 0 at the first video frame).

- Level: RMS over `audio.rms_window_s` windows, 20*log10(rms) dBFS (a -20 dB RMS tone reads -20).
- Quiet intervals: level below `audio.quiet_dbfs` for at least `audio.quiet_min_s` (whole clip, as the
  reel's timeline shows "Quiet intervals" on the answer audio).
- Pitch (`audio.pitch_tracker`): Parselmouth (Praat autocorrelation, default), librosa pYIN or SwiftF0, inside
  guest turns only (minus overlaps; turns from s07_guest's
  guest lock), two-pass range,
  isolated octave jumps removed. Baseline = median of the guest's voiced frames.
  Parselmouth bundles Praat and is GPL-3.0; pYIN (ISC, no weights) is the tracker for a build that is sold or
  distributed. SwiftF0's weights come from non-commercial training data (MODELS.md).
  Praat's octave-candidate check (octave_ambiguous) runs only with Parselmouth; the other checks run for all.
- Per word: peak pitch. Rolling speaking rate in syllables per second.
- Display channels per video frame: disp_pitch_hz / disp_pitch_pct, smoothed here so the player never smooths.

Outputs: audio.json, audio_display.npz; debug: s06_audio_overview.png + s06_audio_pNN.png (15 s pages)
"""

from __future__ import annotations

import math

import numpy as np
import soundfile as sf

from scope.config import AudioCfg
from scope.filters import valid_runs
from scope.job import Job, Stage

# --------------------------------------------------------------------------------------------
# Signal functions (unit-tested)
# --------------------------------------------------------------------------------------------


def grid_len(duration_s: float, hop: float) -> int:
    return int(round(duration_s / hop))


def level_dbfs(x: np.ndarray, sr: int, hop: float, win: float, n: int, floor_db: float = -100.0) -> np.ndarray:
    """RMS level in dBFS over a centred window at t_i = i * hop."""
    x64 = x.astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(x64 * x64)])
    half = int(round(win * sr / 2))
    centres = np.round(np.arange(n) * hop * sr).astype(int)
    a = np.clip(centres - half, 0, x.size)
    b = np.clip(centres + half, 0, x.size)
    width = np.maximum(b - a, 1)
    ms = (cs[b] - cs[a]) / width
    db = 10 * np.log10(np.maximum(ms, 1e-20))
    return np.maximum(db, floor_db)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is True."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))


def quiet_intervals(level: np.ndarray, hop: float, threshold: float, min_s: float) -> list[tuple[float, float]]:
    out = []
    for a, b in runs(level < threshold):
        if (b - a) * hop >= min_s - 1e-9:
            out.append((round(a * hop, 3), round(b * hop, 3)))
    return out


def region_mask(n: int, hop: float, regions: list[tuple[float, float]]) -> np.ndarray:
    m = np.zeros(n, bool)
    t = np.arange(n) * hop
    for a, b in regions:
        m |= (t >= a) & (t < b)
    return m


def subtract(regions: list[tuple[float, float]], holes: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for a, b in regions:
        pieces = [(a, b)]
        for h0, h1 in holes:
            nxt = []
            for p0, p1 in pieces:
                if h1 <= p0 or h0 >= p1:
                    nxt.append((p0, p1))
                    continue
                if h0 > p0:
                    nxt.append((p0, h0))
                if h1 < p1:
                    nxt.append((h1, p1))
            pieces = nxt
        out += [p for p in pieces if p[1] > p[0]]
    return out


def praat_pitch(x: np.ndarray, sr: int, hop: float, n: int, floor: float, ceiling: float) -> np.ndarray:
    """F0 in Hz on the grid t_i = i * hop; NaN where unvoiced."""
    import parselmouth

    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=hop, pitch_floor=floor, pitch_ceiling=ceiling)
    times = np.asarray(pitch.xs())
    freq = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    freq[freq <= 0] = np.nan
    out = np.full(n, np.nan)
    if times.size == 0:
        return out
    k = np.round((np.arange(n) * hop - times[0]) / hop).astype(int)
    ok = (k >= 0) & (k < times.size)
    ok &= np.abs(times[np.clip(k, 0, times.size - 1)] - np.arange(n) * hop) <= hop / 2 + 1e-9
    out[ok] = freq[k[ok]]
    return out


def _to_grid(times: np.ndarray, freq: np.ndarray, hop: float, n: int, tol: float) -> np.ndarray:
    """Values at frame times -> the grid t_i = i * hop (nearest frame within `tol` s; NaN elsewhere)."""
    out = np.full(n, np.nan)
    if times.size == 0:
        return out
    t = np.arange(n) * hop
    k = np.clip(np.searchsorted(times, t), 1, max(1, times.size - 1))
    k = np.where(np.abs(times[k - 1] - t) <= np.abs(times[np.minimum(k, times.size - 1)] - t), k - 1,
                 np.minimum(k, times.size - 1))
    ok = np.abs(times[k] - t) <= tol
    out[ok] = freq[k[ok]]
    return out


def pyin_pitch(x: np.ndarray, sr: int, hop: float, n: int, floor: float, ceiling: float) -> np.ndarray:
    """librosa pYIN (probabilistic YIN; ISC, no trained weights) on the same grid; NaN where unvoiced."""
    import librosa

    hop_len = int(round(hop * sr))
    frame = 1 << int(math.ceil(math.log2(max(2.5 * sr / floor, 4 * hop_len))))  # >= 2.5 periods of the floor
    f0, voiced, _ = librosa.pyin(x.astype(np.float64), fmin=floor, fmax=ceiling, sr=sr, frame_length=frame,
                                 hop_length=hop_len, center=True)
    f0 = np.where(voiced, f0, np.nan)
    return _to_grid(np.arange(f0.size) * hop_len / sr, f0, hop, n, hop / 2 + 1e-9)


def swiftf0_pitch(x: np.ndarray, sr: int, hop: float, n: int, floor: float, ceiling: float,
                  min_confidence: float = 0.5) -> np.ndarray:
    """SwiftF0 (MIT code; weights from non-commercial data) on its 16 ms frames, nearest frame onto the grid."""
    from swift_f0 import SwiftF0

    ceiling = max(ceiling, 1.05 * floor)
    r = SwiftF0().detect(x.astype(np.float32), sr, fmin=floor, fmax=ceiling)
    f = np.where(np.asarray(r.confidence) >= min_confidence, np.asarray(r.pitch_hz, np.float64), np.nan)
    return _to_grid(np.asarray(r.timestamps, np.float64), f, hop, n, 0.008 + 1e-9)


def track_pitch(tracker: str, x: np.ndarray, sr: int, hop: float, n: int, floor: float, ceiling: float
                ) -> np.ndarray:
    if tracker == "pyin":
        return pyin_pitch(x, sr, hop, n, floor, ceiling)
    if tracker == "swiftf0":
        return swiftf0_pitch(x, sr, hop, n, floor, ceiling)
    return praat_pitch(x, sr, hop, n, floor, ceiling)


def octave_ambiguous(x: np.ndarray, sr: int, hop: float, n: int, floor: float, ceiling: float, above_hz: float,
                     half_strength: float) -> np.ndarray:
    """Frames whose pitch reads above `above_hz` while Praat also holds a candidate at half that frequency
    (within 8%) at least `half_strength` times as strong: an octave choice the tracker could not settle.
    On the VOA clip these were voicing onsets reading 230-254 Hz with a 115-127 Hz candidate at 0.74-0.98 of
    the selected strength, next to a 129 Hz median."""
    import parselmouth

    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=hop, pitch_floor=floor, pitch_ceiling=ceiling)
    out = np.zeros(n, bool)
    freq = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
    times = np.asarray(pitch.xs())
    for j in np.flatnonzero(freq > above_hz):
        fr = pitch.get_frame(int(j) + 1)
        f, st = fr.selected.frequency, fr.selected.strength
        half = [c.strength for c in fr.candidates if c.frequency > 0 and abs(c.frequency - f / 2) <= 0.08 * f / 2]
        if half and max(half) >= half_strength * st:
            k = int(round(times[j] / hop))
            if 0 <= k < n:
                out[k] = True
    return out


def auto_range(values: np.ndarray, cfg: AudioCfg) -> tuple[float, float]:
    """Hirst two-pass range: floor = f_lo * q_lo, ceiling = f_hi * q_hi of the first pass."""
    lo = cfg.auto_floor_factor * float(np.quantile(values, cfg.auto_floor_quantile))
    hi = cfg.auto_ceiling_factor * float(np.quantile(values, cfg.auto_ceiling_quantile))
    lo = max(lo, 40.0)
    return lo, max(hi, lo * 2)


def remove_octave_jumps(f0: np.ndarray, ratio: float, half_window: int, step_ratio: float = 1.5,
                        ambiguous: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Drop octave errors. Two checks:

    1. Within a voiced run, split where consecutive frames jump by more than `step_ratio` (a voice does not
       move 50% in one 10 ms hop), then drop short pieces (< half_window frames) that sit more than
       `step_ratio` from the longest piece next to them. This catches doubled frames at voicing onset, which
       have no voiced context before them and so slip past check 2 (seen on the VOA clip: 225-252 Hz for
       40 ms, then 131 Hz). Runs first, so check 2 cannot split a run before this sees it.
    2. A voiced frame more than `ratio` from the median of its voiced neighbours (isolated jumps).
    `ambiguous` (from octave_ambiguous) marks more frames to drop; check 1 still sees the original contour.
    """
    out = f0.copy()
    drop = np.zeros(f0.size, bool)
    for s, e in valid_runs(~np.isnan(f0)):
        seg = f0[s:e]
        cuts = [0] + [k for k in range(1, seg.size) if max(seg[k] / seg[k - 1], seg[k - 1] / seg[k]) > step_ratio]
        pieces = list(zip(cuts, cuts[1:] + [seg.size], strict=True))
        if len(pieces) < 2:
            continue
        meds = [float(np.median(seg[a:b])) for a, b in pieces]
        for k, (a, b) in enumerate(pieces):
            if b - a >= half_window:
                continue
            nbrs = [j for j in (k - 1, k + 1) if 0 <= j < len(pieces)]
            ref = max(nbrs, key=lambda j: pieces[j][1] - pieces[j][0])
            if pieces[ref][1] - pieces[ref][0] <= b - a:
                continue
            rr = meds[k] / meds[ref]
            if rr > step_ratio or rr < 1 / step_ratio:
                drop[s + a : s + b] = True
    if ambiguous is not None:
        drop |= ambiguous & ~np.isnan(f0)
    out[drop] = np.nan
    dropped = int(drop.sum())
    src = out.copy()
    for i in np.flatnonzero(~np.isnan(src)):
        lo, hi = max(0, i - half_window), min(f0.size, i + half_window + 1)
        neigh = src[lo:hi]
        neigh = neigh[~np.isnan(neigh)]
        if neigh.size < 3:
            continue
        r = src[i] / float(np.median(neigh))
        if r > ratio or r < 1 / ratio:
            out[i] = np.nan
            dropped += 1
    return out, dropped


def drop_islands(f0: np.ndarray, max_len: int, context: int, step_ratio: float) -> tuple[np.ndarray, int]:
    """Drop short voiced islands (< max_len frames, separated from other voicing by unvoiced frames) whose median
    is more than `step_ratio` from the median of the voiced frames within `context` frames on either side.
    Seen on the VOA clip: "aspects" voiced at 110 Hz, then a 30 ms island at 216-225 Hz in the fricative after
    it; the island is its own voiced run, so the within-run step check never sees it."""
    out = f0.copy()
    runs = valid_runs(~np.isnan(f0))
    dropped = 0
    for s, e in runs:
        if e - s >= max_len:
            continue
        lo, hi = max(0, s - context), min(f0.size, e + context)
        around = np.concatenate([f0[lo:s], f0[e:hi]])
        around = around[~np.isnan(around)]
        if around.size < max_len:
            continue
        r = float(np.median(f0[s:e])) / float(np.median(around))
        if r > step_ratio or r < 1 / step_ratio:
            out[s:e] = np.nan
            dropped += e - s
    return out, dropped


def word_peaks(f0: np.ndarray, hop: float, words: list[dict], is_guest: list[bool],
               min_frames: int = 3) -> list[float | None]:
    """Peak pitch per guest word, held for at least `min_frames` consecutive voiced frames (the highest
    running minimum), so one stray frame cannot become a word's peak."""
    peaks: list[float | None] = []
    m = max(1, min_frames)
    for w, g in zip(words, is_guest, strict=True):
        if not g:
            peaks.append(None)
            continue
        a, b = int(math.floor(w["startS"] / hop)), int(math.ceil(w["endS"] / hop))
        seg = f0[max(a, 0) : max(min(b, f0.size), 0)]
        best = None
        for k in range(0, seg.size - m + 1):
            win = seg[k : k + m]
            if not np.isnan(win).any():
                v = float(win.min())
                best = v if best is None or v > best else best
        peaks.append(round(best, 1) if best is not None else None)
    return peaks


def speaking_rate(words: list[dict], is_guest: list[bool], n: int, hop: float, window: float) -> np.ndarray:
    """Syllables per second of guest words whose midpoint lies in a centred window."""
    counts = np.zeros(n)
    for w, g in zip(words, is_guest, strict=True):
        if g:
            k = int(round((w["startS"] + w["endS"]) / 2 / hop))
            if 0 <= k < n:
                counts[k] += w["syllables"]
    cs = np.concatenate([[0.0], np.cumsum(counts)])
    half = int(round(window / 2 / hop))
    i = np.arange(n)
    return (cs[np.clip(i + half, 0, n)] - cs[np.clip(i - half, 0, n)]) / window


def display_pitch(f0: np.ndarray, hop: float, fps: float, num_frames: int, smooth_s: float,
                  min_voiced: float = 0.5) -> np.ndarray:
    """Per video frame: median voiced F0 in a centred window; NaN if under half the window is voiced."""
    half = max(1, int(round(smooth_s / 2 / hop)))
    out = np.full(num_frames, np.nan)
    for k in range(num_frames):
        c = int(round(k / fps / hop))
        seg = f0[max(0, c - half) : min(f0.size, c + half + 1)]
        if seg.size == 0:
            continue
        voiced = seg[~np.isnan(seg)]
        if voiced.size >= min_voiced * seg.size and c < f0.size and not np.isnan(f0[c]):
            out[k] = float(np.median(voiced))
    return out


# --------------------------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------------------------
def run(job: Job) -> dict:
    ac = job.cfg.audio
    ingest = job.read_json("ingest.json")
    words = job.read_json("transcript.json")["words"]
    dia = job.read_json("guest.json")  # final guest lock (s07_guest): diarization or audio-visual
    x, sr = sf.read(job.path("audio16k.wav"), dtype="float32")
    hop = ac.hop_s
    n = grid_len(ingest["durationS"], hop)

    level = level_dbfs(x, sr, hop, ac.rms_window_s, n)
    quiet = quiet_intervals(level, hop, ac.quiet_dbfs, ac.quiet_min_s)

    guest = dia["guestSpeakerId"]
    guest_turns = [(t["startS"], t["endS"]) for t in dia["turns"] if t["speakerId"] == guest]
    holes = [(o["startS"], o["endS"]) for o in dia["overlaps"]] if job.cfg.diarization.drop_overlap else []
    regions = subtract(guest_turns, holes)
    mask = region_mask(n, hop, regions)

    if ac.pitch_floor_hz is not None and ac.pitch_ceiling_hz is not None:
        floor, ceiling, mode = ac.pitch_floor_hz, ac.pitch_ceiling_hz, "fixed"
    else:
        first = track_pitch(ac.pitch_tracker, x, sr, hop, n, *ac.first_pass_range_hz)
        vals = first[mask & ~np.isnan(first)]
        if vals.size >= ac.min_voiced_frames:
            (floor, ceiling), mode = auto_range(vals, ac), "auto"
        else:
            (floor, ceiling), mode = ac.first_pass_range_hz, "first_pass_only"
    f0 = track_pitch(ac.pitch_tracker, x, sr, hop, n, floor, ceiling)
    f0[~mask] = np.nan
    ref = float(np.nanmedian(f0)) if np.isfinite(f0).any() else floor
    amb = (octave_ambiguous(x, sr, hop, n, floor, ceiling, ac.octave_check_above * ref, ac.octave_half_strength)
           if ac.pitch_tracker == "parselmouth" else None)
    f0, dropped = remove_octave_jumps(f0, ac.octave_jump_ratio, max(1, int(round(ac.octave_window_s / hop))),
                                      ac.octave_step_ratio, amb)
    f0, n_islands = drop_islands(f0, max(1, int(round(ac.octave_island_max_s / hop))),
                                 max(1, int(round(ac.octave_island_context_s / hop))), ac.octave_step_ratio)
    dropped += n_islands
    voiced = f0[~np.isnan(f0)]
    baseline = float(np.median(voiced)) if voiced.size >= ac.min_voiced_frames else None

    is_guest = [s == guest for s in dia["wordSpeakers"]]
    peaks = word_peaks(f0, hop, words, is_guest, ac.peak_min_frames)
    rate = speaking_rate(words, is_guest, n, hop, ac.speaking_rate_window_s)

    fps, nf = ingest["fps"], ingest["numFrames"]
    disp_hz = display_pitch(f0, hop, fps, nf, job.cfg.display.smooth_window_s)
    disp_pct = (disp_hz / baseline - 1) * 100 if baseline else np.full(nf, np.nan)
    np.savez(job.path("audio_display.npz"), disp_pitch_hz=disp_hz.astype(np.float32),
             disp_pitch_pct=disp_pct.astype(np.float32))

    result = {
        "hopS": hop,
        "n": n,
        "guestSpeakerId": guest,
        "baselineHz": None if baseline is None else round(baseline, 2),
        "pitchFloorHz": round(floor, 1),
        "pitchCeilingHz": round(ceiling, 1),
        "rangeMode": mode,
        "pitchTracker": ac.pitch_tracker,
        "voicedFrames": int(voiced.size),
        "droppedOctaveFrames": dropped,
        "guestRegions": [{"startS": round(a, 3), "endS": round(b, 3)} for a, b in regions],
        "quietIntervals": [{"startS": a, "endS": b} for a, b in quiet],
        "wordPeakF0Hz": peaks,
        "f0Hz": [None if np.isnan(v) else round(float(v), 2) for v in f0],
        "levelDbfs": [round(float(v), 2) for v in level],
        "syllableRate": [round(float(v), 3) for v in rate],
    }
    job.write_json("audio.json", result)
    if job.debug:
        from scope.stages.s06_debug import plot_audio

        plot_audio(job, words, dia, result)
    return {"baselineHz": result["baselineHz"], "range": [result["pitchFloorHz"], result["pitchCeilingHz"]],
            "rangeMode": mode, "voicedFrames": int(voiced.size), "quietIntervals": len(quiet),
            "droppedOctaveFrames": dropped}


STAGE = Stage(
    name="s06_audio",
    run=run,
    outputs=["audio.json", "audio_display.npz"],
    config_keys=["audio", "display", "diarization"],
    depends=["s01_ingest", "s03_transcript", "s05_diarize", "s07_guest"],
    version=5,  # 2: guest turns from s07_guest; 3: onset step check; 4: octave ambiguity, held peaks; 5: islands
)

"""s11 candidates: rule detectors over the measured tracks and the transcript -> evidence items.

Each item is something observable with its exact numbers. Nothing here interprets intent; the
words come later (s12), and every number a card shows must come from one of these items.

Detectors (thresholds in config.yaml `candidates`):
  brow_raise   brow_raise z-score >= brow_raise_sd for >= brow_min_hold_s (forehead)
  head_tilt    lens tilt >= head_roll_deg from the guest's median tilt for >= tilt_min_hold_s (eyes)
  smile        smile score >= smile_score for >= smile_min_hold_s (mouth)
  open_hands   palms_open_score >= palms_open_score for >= palms_min_hold_s (upper_body)
  pitch_peak   a stressed word's peak pitch >= pitch_rise_pct above the guest's baseline (face)
  repetition   a 2-4 word phrase said >= repeat_min_count times within repeat_window_s (face)
  pause        a quiet interval >= pause_min_s inside a guest turn (face)
  hedge        hedges and qualifiers from the transcript (face)
  topic_shift  the start of each answer, and sentence starts where content words before/after barely overlap

Only the guest's speech and frames count. Face detectors also need landmark_conf >= face.min_landmark_conf
(a turned head reads tilt and brows badly).

Selection: within a kind, items are at least min_gap_s apart (best score wins); across kinds, a round-robin
over the kinds' best items fills max_items, so the list mixes signal types. Output is sorted by time, ids
ev_01, ev_02, ...

Outputs: candidates.json {"evidence": [EvidenceItem...], "counts": {...}}
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from scope.filters import valid_runs
from scope.job import Job, Stage
from scope.text import STOPWORDS, display_word, ends_sentence, norm

FILLERS = frozenset({"um", "uh", "er", "erm", "hmm", "ah", "oh"})
KINDS = ("brow_raise", "head_tilt", "smile", "open_hands", "pitch_peak", "repetition", "pause", "hedge",
         "topic_shift")
REGION = {"brow_raise": "forehead", "head_tilt": "eyes", "smile": "mouth", "open_hands": "upper_body",
          "pitch_peak": "face", "repetition": "face", "pause": "face", "hedge": "face", "topic_shift": "face"}


@dataclass
class Cand:
    kind: str
    at_s: float
    start_s: float
    end_s: float
    score: float
    metrics: dict[str, float | str] = field(default_factory=dict)

    def item(self, i: int) -> dict:
        return {"id": f"ev_{i:02d}", "cueKind": self.kind, "region": REGION[self.kind],
                "atS": round(self.at_s, 3), "startS": round(self.start_s, 3), "endS": round(self.end_s, 3),
                "score": round(float(self.score), 3), "metrics": self.metrics}


def _score(value: float, threshold: float) -> float:
    """0.5 at the threshold, approaching 1 as the value grows (for ranking within a kind)."""
    if threshold <= 0:
        return 0.5
    return float(1.0 - 0.5 * math.exp(-max(value / threshold - 1.0, 0.0) * 2.0))


# --------------------------------------------------------------------------------------- frame-based


def held_peaks(series: np.ndarray, mask: np.ndarray, min_frames: int, fps: float,
               use_abs: bool = False) -> list[tuple[int, int, int]]:
    """(start, end, peak) frame indices of runs where mask holds for >= min_frames."""
    out = []
    for s, e in valid_runs(mask):
        if e - s < max(1, min_frames):
            continue
        seg = np.abs(series[s:e]) if use_abs else series[s:e]
        out.append((s, e, s + int(np.nanargmax(seg))))
    return out


def detect_brow(brow: np.ndarray, ok: np.ndarray, fps: float, sd: float, hold_s: float) -> list[Cand]:
    mask = ok & (np.nan_to_num(brow, nan=-np.inf) >= sd)
    out = []
    for s, e, p in held_peaks(brow, mask, int(round(hold_s * fps)), fps):
        out.append(Cand("brow_raise", p / fps, s / fps, e / fps, _score(float(brow[p]), sd),
                        {"browRaiseSd": round(float(brow[p]), 1), "holdS": round((e - s) / fps, 2)}))
    return out


def detect_tilt(tilt: np.ndarray, ok: np.ndarray, fps: float, delta_deg: float, hold_s: float) -> list[Cand]:
    vals = tilt[ok & ~np.isnan(tilt)]
    if vals.size == 0:
        return []
    med = float(np.median(vals))
    dev = tilt - med
    mask = ok & (np.abs(np.nan_to_num(dev)) >= delta_deg)
    out = []
    for s, e, p in held_peaks(dev, mask, int(round(hold_s * fps)), fps, use_abs=True):
        t = float(tilt[p])
        out.append(Cand("head_tilt", p / fps, s / fps, e / fps, _score(abs(float(dev[p])), delta_deg),
                        {"tiltDeg": round(abs(t), 1), "direction": "clockwise" if t > 0 else "counterclockwise",
                         "medianTiltDeg": round(med, 1), "changeDeg": round(abs(float(dev[p])), 1)}))
    return out


def detect_level(kind: str, metric: str, series: np.ndarray, ok: np.ndarray, fps: float, thr: float,
                 hold_s: float) -> list[Cand]:
    mask = ok & (np.nan_to_num(series, nan=-np.inf) >= thr)
    return [Cand(kind, p / fps, s / fps, e / fps, _score(float(series[p]), thr), {metric: round(float(series[p]), 2)})
            for s, e, p in held_peaks(series, mask, int(round(hold_s * fps)), fps)]


# --------------------------------------------------------------------------------------- word-based


def guest_runs(words: list[dict], speakers: list[str], guest: str) -> list[list[int]]:
    """Maximal runs of consecutive guest words (indices into words): the guest's turns, word by word."""
    runs: list[list[int]] = []
    for i, s in enumerate(speakers):
        if s != guest:
            continue
        if runs and runs[-1][-1] == i - 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def detect_pitch(words: list[dict], idx: list[int], peaks: list[float | None], f0: list[float | None], hop: float,
                 baseline: float, rise_pct: float, min_word_s: float) -> list[Cand]:
    """Stressed words (peak above both guest neighbours) at least rise_pct above the baseline."""
    out = []
    thr = baseline * (1 + rise_pct / 100)
    for j, i in enumerate(idx):
        w, p = words[i], peaks[i]
        if p is None or (w["endS"] - w["startS"]) < min_word_s or p < thr:
            continue
        neigh = [peaks[idx[k]] for k in (j - 1, j + 1) if 0 <= k < len(idx) and peaks[idx[k]] is not None]
        if any(q is not None and q > p for q in neigh):
            continue
        a, b = int(w["startS"] / hop), int(math.ceil(w["endS"] / hop)) + 1
        seg = [(k, v) for k, v in enumerate(f0[a:b], start=a) if v is not None]
        at = (max(seg, key=lambda kv: kv[1])[0] * hop) if seg else (w["startS"] + w["endS"]) / 2
        out.append(Cand("pitch_peak", at, w["startS"], w["endS"], _score(p, thr),
                        {"peakF0Hz": round(p), "word": display_word(w["text"]), "baselineHz": round(baseline),
                         "pctAboveBaseline": round((p / baseline - 1) * 100)}))
    return out


def detect_repetition(words: list[dict], runs: list[list[int]], n_min: int, n_max: int, min_count: int,
                      window_s: float) -> list[Cand]:
    """Phrases of n_min..n_max words repeated min_count+ times within window_s (non-overlapping, one turn)."""
    out: list[Cand] = []
    used: set[int] = set()
    for n in range(n_max, n_min - 1, -1):  # longest first; shorter phrases inside a found one are skipped
        for run in runs:
            toks = [norm(words[i]["text"]) for i in run]
            pos: dict[tuple[str, ...], list[int]] = defaultdict(list)
            for k in range(len(run) - n + 1):
                g = tuple(toks[k : k + n])
                if all(g) and not all(t in FILLERS for t in g):
                    pos[g].append(k)
            for ks in pos.values():
                occ: list[int] = []
                for k in ks:  # non-overlapping occurrences
                    if not occ or k >= occ[-1] + n:
                        occ.append(k)
                best: list[int] = []
                for a in range(len(occ)):
                    group = [k for k in occ[a:] if words[run[k]]["startS"] - words[run[occ[a]]]["startS"] <= window_s]
                    if len(group) > len(best):
                        best = group
                if len(best) < min_count:
                    continue
                cover = {run[k + d] for k in best for d in range(n)}
                if cover & used:
                    continue
                used |= cover
                first, last = run[best[0]], run[best[-1]]
                phrase = " ".join(display_word(words[run[best[0]] + d]["text"]) for d in range(n))
                span = words[last]["startS"] - words[first]["startS"]
                out.append(Cand("repetition", words[last]["startS"], words[first]["startS"],
                                words[last + n - 1]["endS"], _score(len(best), min_count),
                                {"phrase": phrase, "count": len(best), "withinS": round(max(span, 0.1), 1)}))
    return out


def detect_pauses(quiet: list[dict], words: list[dict], runs: list[list[int]], min_s: float,
                  cuts_s: list[float] | None = None) -> list[Cand]:
    """Quiet intervals >= min_s that fall between two words of the same guest turn. A silence with a shot cut
    inside is an edit (a question card, a cutaway), not the speaker pausing, so it is skipped."""
    out = []
    for q in quiet:
        dur = q["endS"] - q["startS"]
        if dur < min_s or any(q["startS"] + 0.05 < c < q["endS"] - 0.05 for c in cuts_s or ()):
            continue
        for run in runs:
            if words[run[0]]["startS"] < q["startS"] and q["endS"] < words[run[-1]]["endS"]:
                after = next((i for i in run if words[i]["startS"] >= q["endS"] - 0.05), None)
                before = next((i for i in reversed(run) if words[i]["endS"] <= q["startS"] + 0.05), None)
                if after is None or before is None:
                    break
                out.append(Cand("pause", q["startS"], q["startS"], q["endS"], _score(dur, min_s),
                                {"pauseS": round(dur, 1), "wordBefore": display_word(words[before]["text"]),
                                 "wordAfter": display_word(words[after]["text"])}))
                break
    return out


def detect_hedges(words: list[dict], runs: list[list[int]], qualifiers: list[str]) -> list[Cand]:
    """Hedge phrases (tagged in s03) and qualifier words, one item per contiguous phrase."""
    quals = {norm(q) for q in qualifiers}
    out = []
    for run in runs:
        k = 0
        while k < len(run):
            i = run[k]
            if words[i].get("isHedge"):
                j = k
                while j + 1 < len(run) and words[run[j + 1]].get("isHedge"):
                    j += 1
                phrase = " ".join(display_word(words[run[m]]["text"]) for m in range(k, j + 1))
                out.append(Cand("hedge", words[i]["startS"], words[i]["startS"], words[run[j]]["endS"], 0.6,
                                {"phrase": phrase, "type": "hedge"}))
                k = j + 1
                continue
            if norm(words[i]["text"]) in quals:
                out.append(Cand("hedge", words[i]["startS"], words[i]["startS"], words[i]["endS"], 0.45,
                                {"phrase": display_word(words[i]["text"]), "type": "qualifier"}))
            k += 1
    return out


def detect_topics(words: list[dict], runs: list[list[int]], window_s: float, max_overlap: float, min_words: int,
                  stop: frozenset[str]) -> list[Cand]:
    """Answer starts, and in-answer sentence starts where content words before/after barely overlap."""
    gw = [i for run in runs for i in run]
    content = {i: norm(words[i]["text"]) for i in gw}
    content = {i: t for i, t in content.items() if t and t not in stop and not t.isdigit()}

    def first_words(start: int, run: list[int]) -> str:
        k = run.index(start)
        return " ".join(display_word(words[i]["text"]) for i in run[k : k + 4])

    out = []
    for run in runs:
        out.append(Cand("topic_shift", words[run[0]]["startS"], words[run[0]]["startS"], words[run[0]]["endS"], 0.55,
                        {"firstWords": first_words(run[0], run), "type": "answer start"}))
        for k in range(1, len(run)):
            i = run[k]
            if not ends_sentence(words[run[k - 1]]["text"]):
                continue
            t = words[i]["startS"]
            before = {content[j] for j in gw if j in content and t - window_s <= words[j]["startS"] < t}
            after = {content[j] for j in gw if j in content and t <= words[j]["startS"] < t + window_s}
            if len(before) < min_words or len(after) < min_words:
                continue
            jac = len(before & after) / len(before | after)
            if jac <= max_overlap:
                score = 0.5 + 0.25 * (1 - jac / max(max_overlap, 1e-6))
                out.append(Cand("topic_shift", t, t, words[i]["endS"], score,
                                {"firstWords": first_words(i, run), "type": "new subject",
                                 "overlap": round(jac, 2)}))
    return out


# --------------------------------------------------------------------------------------- selection


def select(cands: list[Cand], max_items: int, min_gap_s: float) -> list[Cand]:
    """Per kind: greedy by score with min_gap_s spacing. Across kinds: round-robin by best score."""
    per_kind: dict[str, list[Cand]] = {}
    for kind in KINDS:
        kept: list[Cand] = []
        for c in sorted((c for c in cands if c.kind == kind), key=lambda c: (-c.score, c.at_s)):
            if all(abs(c.at_s - k.at_s) >= min_gap_s for k in kept):
                kept.append(c)
        if kept:
            per_kind[kind] = kept
    chosen: list[Cand] = []
    depth = 0
    while len(chosen) < max_items and any(len(v) > depth for v in per_kind.values()):
        layer = [v[depth] for v in per_kind.values() if len(v) > depth]
        for c in sorted(layer, key=lambda c: -c.score):
            if len(chosen) < max_items:
                chosen.append(c)
        depth += 1
    return sorted(chosen, key=lambda c: (c.at_s, c.kind))


def rerank_learned(job: Job, cands: list[Cand]) -> tuple[str, str | None]:
    """`candidates.detector: learned` (Phase 9): replace each candidate's rank score with the learned picker's
    peak moment probability over its span. Only the order changes; every metric stays measured. Falls back to
    the heuristic, with the reason, when the model is missing, stale or did not beat the rules."""
    if job.cfg.candidates.detector != "learned":
        return "heuristic", None
    from scope.picker import infer
    from scope.picker.train import learned_scores

    picker, why = infer.load(job.cfg.resolve(job.cfg.picker.model_dir))
    if picker is None:
        job.log(f"[s11] learned picker unavailable, using the rules: {why}")
        return "heuristic", why
    prob, t = picker.moment_prob(job.cache)
    spans = [{"startS": c.start_s, "endS": c.end_s} for c in cands]
    for c, s in zip(cands, learned_scores(prob, t, spans, job.cfg.picker.span_pad_s), strict=True):
        c.score = float(s)
    return "learned", None


# --------------------------------------------------------------------------------------- stage


def run(job: Job) -> dict:
    cc, fc = job.cfg.candidates, job.cfg.face
    ingest = job.read_json("ingest.json")
    fps, nf = ingest["fps"], ingest["numFrames"]
    words = job.read_json("transcript.json")["words"]
    guest = job.read_json("guest.json")
    audio = job.read_json("audio.json")
    ch = job.read_npz("face_channels.npz")
    body = job.read_npz("body.npz")
    speakers = guest["wordSpeakers"]
    g_id = guest["guestSpeakerId"]

    t = np.arange(nf) / fps
    in_turn = np.zeros(nf, bool)
    for tr in guest["guestTurns"]:
        in_turn |= (t >= tr["startS"] - 0.3) & (t <= tr["endS"] + 0.3)
    conf = np.nan_to_num(ch["landmark_conf"], nan=0.0)
    face_ok = in_turn & (conf >= fc.min_landmark_conf)

    runs = guest_runs(words, speakers, g_id)
    gidx = [i for r in runs for i in r]
    cands: list[Cand] = []
    cands += detect_brow(ch["brow_raise"], face_ok, fps, cc.brow_raise_sd, cc.brow_min_hold_s)
    cands += detect_tilt(ch["lens_tilt_deg"], face_ok, fps, cc.head_roll_deg, cc.tilt_min_hold_s)
    cands += detect_level("smile", "smileScore", ch["smile"], face_ok, fps, cc.smile_score, cc.smile_min_hold_s)
    cands += detect_level("open_hands", "palmsOpenScore", body["palms_open_score"], in_turn, fps,
                          cc.palms_open_score, cc.palms_min_hold_s)
    if audio.get("baselineHz"):
        cands += detect_pitch(words, gidx, audio["wordPeakF0Hz"], audio["f0Hz"], audio["hopS"], audio["baselineHz"],
                              cc.pitch_rise_pct, cc.pitch_min_word_s)
    cands += detect_repetition(words, runs, cc.repeat_ngram_min, cc.repeat_ngram_max, cc.repeat_min_count,
                               cc.repeat_window_s)
    cuts_s = [float(sh["startS"]) for sh in job.read_json("face.json")["shots"][1:]]
    cands += detect_pauses(audio["quietIntervals"], words, runs, cc.pause_min_s, cuts_s)
    cands += detect_hedges(words, runs, cc.qualifiers)
    cands += detect_topics(words, runs, cc.topic_window_s, cc.topic_max_overlap, cc.topic_min_words,
                           STOPWORDS | {norm(w) for w in cc.stopwords_extra})

    found = {k: sum(c.kind == k for c in cands) for k in KINDS}
    detector, why = rerank_learned(job, cands)
    chosen = select(cands, cc.max_items, cc.min_gap_s)
    evidence = [c.item(i + 1) for i, c in enumerate(chosen)]
    counts = {k: sum(e["cueKind"] == k for e in evidence) for k in KINDS}
    job.write_json("candidates.json", {"evidence": evidence, "found": found, "counts": counts, "detector": detector,
                                       **({"detectorNote": why} if why else {})})
    return {"evidence": len(evidence), "detector": detector, "counts": {k: v for k, v in counts.items() if v}}


STAGE = Stage(
    name="s11_candidates",
    run=run,
    outputs=["candidates.json"],
    config_keys=["candidates", "face.min_landmark_conf", "picker.model_dir", "picker.span_pad_s"],
    depends=["s01_ingest", "s03_transcript", "s07_guest", "s10_body", "s06_audio"],
    version=2,  # 2: a silence across a shot cut is an edit, not a pause
)

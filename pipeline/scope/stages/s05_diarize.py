"""s05 diarize (audio part): who speaks when, word speakers, turn edges snapped to words, the guest.

pyannote speaker-diarization-community-1 (gated: HF_TOKEN). Audio is passed in memory.
Without a token, or if pyannote fails, falls back to one speaker with turns split at long word gaps
(the plan's fallback is a manual --guest choice; with one speaker that choice is trivial).
Face-based guest locking (active-speaker detection) is added in Phase 7.

Outputs: diarization.json
  {backend, fallbackReason, turns, overlaps, guestSpeakerId, speakerTotals, wordSpeakers}
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from scope.job import Job, Stage
from scope.stages.s03_transcript import load_audio
from scope.vram import gpu_stage


@dataclass
class Turn:
    speaker: str
    start: float
    end: float

    def as_dict(self) -> dict:
        return {"speakerId": self.speaker, "startS": round(self.start, 3), "endS": round(self.end, 3)}


# --------------------------------------------------------------------------------------------
# Pure logic (unit-tested)
# --------------------------------------------------------------------------------------------
def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_words(words: list[dict], turns: list[Turn], tolerance: float) -> list[int | None]:
    """Index of the turn each word belongs to: most overlap, else the nearest turn within `tolerance`."""
    out: list[int | None] = []
    for w in words:
        s, e = w["startS"], w["endS"]
        best, best_ov = None, 0.0
        for i, t in enumerate(turns):
            ov = overlap(s, e, t.start, t.end)
            if ov > best_ov:
                best, best_ov = i, ov
        if best is None:
            dists = [(max(t.start - e, s - t.end, 0.0), i) for i, t in enumerate(turns)]
            if dists:
                d, i = min(dists)
                if d <= tolerance:
                    best = i
        out.append(best)
    return out


def snap_turns(turns: list[Turn], words: list[dict], owner: list[int | None]) -> list[Turn]:
    """Extend each turn outward to cover every word assigned to it, so no syllable is cut."""
    out = [Turn(t.speaker, t.start, t.end) for t in turns]
    for w, i in zip(words, owner, strict=True):
        if i is None:
            continue
        out[i].start = min(out[i].start, w["startS"])
        out[i].end = max(out[i].end, w["endS"])
    return out


def merge_turns(turns: list[Turn], gap: float) -> list[Turn]:
    """Merge consecutive turns of the same speaker separated by less than `gap` seconds."""
    merged: list[Turn] = []
    for t in sorted(turns, key=lambda t: t.start):
        last = next((m for m in reversed(merged) if m.speaker == t.speaker), None)
        others_between = last is not None and any(
            m.speaker != t.speaker and m.start >= last.end and m.end <= t.start for m in merged
        )
        if last is not None and t.start - last.end < gap and not others_between:
            last.end = max(last.end, t.end)
        else:
            merged.append(Turn(t.speaker, t.start, t.end))
    return sorted(merged, key=lambda t: t.start)


def overlap_intervals(turns: list[Turn]) -> list[tuple[float, float]]:
    """Intervals where two or more different speakers are active."""
    events = sorted([(t.start, 1, t.speaker) for t in turns] + [(t.end, -1, t.speaker) for t in turns],
                    key=lambda e: (e[0], e[1]))
    active: dict[str, int] = {}
    out: list[tuple[float, float]] = []
    start = None
    for time, kind, spk in events:
        active[spk] = active.get(spk, 0) + kind
        n = sum(1 for v in active.values() if v > 0)
        if n >= 2 and start is None:
            start = time
        elif n < 2 and start is not None:
            if time > start:
                out.append((start, time))
            start = None
    return out


def fallback_turns(words: list[dict], gap: float, speaker: str = "SPEAKER_00") -> list[Turn]:
    """One speaker; a new turn wherever words are more than `gap` seconds apart."""
    turns: list[Turn] = []
    for w in words:
        if turns and w["startS"] - turns[-1].end <= gap:
            turns[-1].end = max(turns[-1].end, w["endS"])
        else:
            turns.append(Turn(speaker, w["startS"], w["endS"]))
    return turns


def pick_guest(turns: list[Turn], override: str | None) -> tuple[str, dict[str, float]]:
    totals: dict[str, float] = {}
    for t in turns:
        totals[t.speaker] = totals.get(t.speaker, 0.0) + (t.end - t.start)
    if override:
        if override not in totals:
            raise ValueError(f"--guest {override} is not one of the speakers {sorted(totals)}")
        return override, totals
    if not totals:
        raise ValueError("no speech found")
    return max(totals, key=lambda k: totals[k]), totals


# --------------------------------------------------------------------------------------------
# pyannote
# --------------------------------------------------------------------------------------------
def diarize_pyannote(job: Job, audio: np.ndarray) -> list[Turn]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN not set")
    import torch
    from pyannote.audio import Pipeline

    with gpu_stage("s05_diarize", job.cfg.gpu.stage_max_gb.get("s05_diarize", job.cfg.gpu.default_max_gb)):
        pipeline = Pipeline.from_pretrained(job.cfg.diarization.model, token=token)
        if pipeline is None:
            raise RuntimeError(f"could not load {job.cfg.diarization.model} (accepted its conditions?)")
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
        out = pipeline({"waveform": torch.from_numpy(audio)[None, :], "sample_rate": 16000})
        del pipeline
    # pyannote 4 returns DiarizeOutput; older versions return an Annotation.
    annotation = getattr(out, "speaker_diarization", out)
    return [Turn(str(spk), float(seg.start), float(seg.end))
            for seg, _, spk in annotation.itertracks(yield_label=True)]


def run(job: Job) -> dict:
    dc = job.cfg.diarization
    words = job.read_json("transcript.json")["words"]
    audio = load_audio(job)
    backend, reason = "pyannote", None
    try:
        raw = diarize_pyannote(job, audio)
    except Exception as e:  # noqa: BLE001 - fall back, but record why
        backend, reason = "single_speaker_fallback", f"{type(e).__name__}: {e}"
        job.log(f"[s05] diarization unavailable, using one speaker: {reason}")
        raw = fallback_turns(words, dc.fallback_gap_s)
    overlaps = overlap_intervals(raw)
    turns = merge_turns(raw, dc.merge_gap_s)
    owner = assign_words(words, turns, dc.snap_tolerance_s)
    if dc.snap_turns_to_words:
        turns = snap_turns(turns, words, owner)
    guest, totals = pick_guest(turns, job.guest)
    word_speakers = [turns[i].speaker if i is not None else None for i in owner]
    job.write_json("diarization.json", {
        "backend": backend,
        "fallbackReason": reason,
        "turns": [t.as_dict() for t in turns],
        "overlaps": [{"startS": round(a, 3), "endS": round(b, 3)} for a, b in overlaps],
        "guestSpeakerId": guest,
        "guestOverride": job.guest,
        "speakerTotals": {k: round(v, 2) for k, v in sorted(totals.items())},
        "wordSpeakers": word_speakers,
    })
    return {"backend": backend, "speakers": len(totals), "guest": guest, "turns": len(turns),
            "overlapS": round(sum(b - a for a, b in overlaps), 2)}


STAGE = Stage(
    name="s05_diarize",
    run=run,
    outputs=["diarization.json"],
    config_keys=["diarization"],
    depends=["s01_ingest", "s02_isolate", "s03_transcript"],
    job_keys=["guest"],
    env_keys=["HF_TOKEN"],
)

"""Slow end-to-end check of Phase 1 on the two-voice speech clip (real WhisperX / pyannote / Parselmouth).

Run with:  SCOPE_SLOW=1 uv run pytest pipeline/tests/test_speech_e2e.py
Needs: `uv run scope fixtures --speech` (Windows TTS) and the models (downloaded on first run).
"""

from __future__ import annotations

import json
import os

import pytest

from scope import REPO_ROOT
from scope.config import load_config
from scope.job import Job, run_stages
from scope.stages import all_stages
from scope.text import norm

CLIP = REPO_ROOT / "fixtures" / "synthetic" / "speech_clip.mp4"
TRUTH = REPO_ROOT / "fixtures" / "synthetic" / "speech_clip.truth.json"

pytestmark = [
    pytest.mark.skipif(os.environ.get("SCOPE_SLOW") != "1", reason="slow: set SCOPE_SLOW=1"),
    pytest.mark.skipif(not CLIP.exists(), reason="run `uv run scope fixtures --speech` first"),
]


@pytest.fixture(scope="module")
def job() -> Job:
    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "hf"))
    os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "models" / "torch"))
    j = Job(clip=CLIP, cfg=load_config(), question="Should AI companies merge?", pronoun="he", log=print)
    run_stages(j, all_stages())
    return j


def test_transcript_has_the_answer(job: Job):
    words = [norm(w["text"]) for w in job.read_json("transcript.json")["words"]]
    for expected in ("look", "oversight", "technology", "merge"):
        assert expected in words, expected
    assert "twenty" in words or "20" in words  # Whisper may write numbers as digits
    assert words.count("could") >= 4  # "you could" x3 + "could have"


def test_answer_onset_is_not_cut(job: Job):
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    onset = truth["answer"]["startS"]
    t = job.read_json("transcript.json")["words"]
    first = next(w for w in t if norm(w["text"]) == "look")
    assert onset - 0.10 <= first["startS"] <= onset + 0.30, (first, onset)
    dia = job.read_json("diarization.json")
    i = next(k for k, w in enumerate(t) if norm(w["text"]) == "look")
    spk = dia["wordSpeakers"][i]
    turn = next(tr for tr in dia["turns"] if tr["speakerId"] == spk and tr["startS"] <= first["endS"])
    assert turn["startS"] <= first["startS"], "the turn must start at or before the first word"


def test_guest_pitch_excludes_the_interviewer(job: Job):
    dia = job.read_json("diarization.json")
    if dia["backend"] != "pyannote":
        pytest.skip("needs HF_TOKEN for diarization; the fallback merges both voices")
    assert len(dia["speakerTotals"]) == 2
    a = job.read_json("audio.json")
    assert a["baselineHz"] < 160, "the guest (male TTS voice) baseline must not include the female interviewer"

"""s03 transcript: word-timed transcript (WhisperX + wav2vec2 alignment; faster-whisper fallback).

Audio is passed in memory from audio16k.wav, so neither library needs a system ffmpeg or torchcodec.
Outputs: transcript.json  {backend, language, words: [{text, startS, endS, score, syllables, isHedge, isDisfluency}]}
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

from scope.job import Job, Stage
from scope.text import norm, syllables, tag_phrases
from scope.vram import gpu_stage


def load_audio(job: Job, voice: bool = True) -> np.ndarray:
    """16 kHz mono analysis audio. voice=True (recognition: transcript, diarization, active speaker) returns s02's
    separated voice when the full profile isolated it; measurements always read the source (voice=False)."""
    name = "audio16k.wav"
    iso = job.path("isolate.json")
    if voice and job.cfg.profile == "full" and iso.exists() and job.read_json("isolate.json").get("isolated"):
        name = "audio16k_voice.wav"
    x, sr = sf.read(job.path(name), dtype="float32")
    if sr != 16000:
        raise RuntimeError("whisper models need 16 kHz audio (media.audio_sample_rate)")
    return x


def _device() -> tuple[str, str | None]:
    import torch

    return ("cuda", None) if torch.cuda.is_available() else ("cpu", "int8")


def _budget(job: Job, name: str) -> float:
    return job.cfg.gpu.stage_max_gb.get(name, job.cfg.gpu.default_max_gb)


def transcribe_whisperx(job: Job, audio: np.ndarray) -> tuple[list[dict], str]:
    import whisperx

    tc = job.cfg.transcript
    device, cpu_type = _device()
    asr_options = {"initial_prompt": tc.initial_prompt} if tc.initial_prompt else {}
    with gpu_stage("s03_asr", _budget(job, "s03_asr")):
        model = whisperx.load_model(
            tc.model, device, compute_type=cpu_type or tc.compute_type, language=tc.language,
            asr_options=asr_options or None,
        )
        result = model.transcribe(audio, batch_size=tc.batch_size)
        del model
    language = result["language"]
    with gpu_stage("s03_align", _budget(job, "s03_align")):
        align_model, meta = whisperx.load_align_model(language_code=language, device=device)
        aligned = whisperx.align(result["segments"], align_model, meta, audio, device,
                                 return_char_alignments=False)
        del align_model
    words = []
    for seg in aligned["segments"]:
        for w in seg.get("words", []):
            words.append({"text": w["word"].strip(), "startS": w.get("start"), "endS": w.get("end"),
                          "score": w.get("score")})
    return words, language


def transcribe_faster_whisper(job: Job, audio: np.ndarray) -> tuple[list[dict], str]:
    import torch  # noqa: F401  (loads CUDA DLLs that ctranslate2 needs on Windows)
    from faster_whisper import WhisperModel

    tc = job.cfg.transcript
    device, cpu_type = _device()
    with gpu_stage("s03_asr", _budget(job, "s03_asr")):
        model = WhisperModel(tc.model, device=device, compute_type=cpu_type or tc.compute_type)
        segments, info = model.transcribe(audio, language=tc.language, word_timestamps=True,
                                          initial_prompt=tc.initial_prompt, vad_filter=False)
        words = [{"text": w.word.strip(), "startS": w.start, "endS": w.end, "score": w.probability}
                 for seg in segments for w in (seg.words or [])]
        del model
    return words, info.language


def fill_missing_times(words: list[dict], duration: float) -> list[dict]:
    """WhisperX leaves some tokens (numbers, symbols) unaligned: place them between their neighbours."""
    def timed(w: dict) -> bool:
        return w["startS"] is not None and w["endS"] is not None

    n, i = len(words), 0
    while i < n:
        if timed(words[i]):
            i += 1
            continue
        j = i
        while j < n and not timed(words[j]):
            j += 1
        a = words[i - 1]["endS"] if i > 0 else 0.0
        b = words[j]["startS"] if j < n else duration
        step = max(b - a, 0.0) / (j - i)  # spread the run of untimed words evenly across the gap
        for k in range(i, j):
            words[k]["startS"], words[k]["endS"] = a + step * (k - i), a + step * (k - i + 1)
            words[k]["aligned"] = False
        i = j
    return words


def finish_words(job: Job, raw: list[dict], duration: float) -> list[dict]:
    words = [w for w in raw if norm(w["text"])]
    words = fill_missing_times(words, duration)
    tokens = [w["text"] for w in words]
    hedges = tag_phrases(tokens, job.cfg.transcript.hedges)
    fillers = tag_phrases(tokens, job.cfg.transcript.fillers)
    out = []
    for w, h, f in zip(words, hedges, fillers, strict=True):
        out.append({
            "text": w["text"],
            "startS": round(float(w["startS"]), 3),
            "endS": round(max(float(w["endS"]), float(w["startS"])), 3),
            "score": None if w.get("score") is None else round(float(w["score"]), 3),
            "aligned": w.get("aligned", True),
            "syllables": syllables(w["text"]),
            "isHedge": h,
            "isDisfluency": f,
        })
    return out


def run(job: Job) -> dict:
    audio = load_audio(job)
    duration = job.read_json("ingest.json")["durationS"]
    backend = job.cfg.transcript.backend
    error = None
    if backend == "whisperx":
        try:
            raw, lang = transcribe_whisperx(job, audio)
        except Exception as e:  # noqa: BLE001 - fall back, but record why
            error = f"{type(e).__name__}: {e}"
            job.log(f"[s03] whisperx failed, falling back to faster-whisper: {error}")
            backend = "faster_whisper"
    if backend == "faster_whisper":
        raw, lang = transcribe_faster_whisper(job, audio)
    words = finish_words(job, raw, duration)
    job.write_json("transcript.json", {"backend": backend, "language": lang, "fallbackReason": error,
                                       "words": words})
    return {"backend": backend, "language": lang, "words": len(words),
            "unaligned": sum(not w["aligned"] for w in words)}


STAGE = Stage(
    name="s03_transcript",
    run=run,
    outputs=["transcript.json"],
    config_keys=["transcript"],
    depends=["s01_ingest", "s02_isolate"],
)

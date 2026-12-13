"""s02 isolate (full profile): separate the voice with HDemucs when the clip is noisy.

Runs only when s01's speech-to-noise estimate is below `ingest.isolate_below_snr_db`; otherwise the audio passes
through untouched. The separated voice feeds recognition only (s03 transcript, s05 diarization and active speaker):
every measured number (pitch, level, quiet intervals) still comes from the source audio, because
separation can smear onsets and add artefacts that would read as pitch.

Model: torchaudio's HDEMUCS_HIGH_MUSDB_PLUS (44.1 kHz stereo), run in overlapping windows with linear
cross-fades, inside gpu_stage(). The weights carry no licence statement and were trained partly on MUSDB18-HQ
(research-only): MODELS.md treats them as non-commercial.

Outputs: isolate.json {isolated, snrDb, ...}; audio16k_voice.wav when isolated.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

from scope.job import Job, Stage
from scope.vram import gpu_stage

VOICE_WAV = "audio16k_voice.wav"


def needs_isolation(snr_db: float, threshold_db: float) -> bool:
    return snr_db < threshold_db


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g, axis=-1).astype(np.float32)


def separate_vocals(x16: np.ndarray, segment_s: float, budget_gb: float) -> np.ndarray:
    """Mono 16 kHz in, mono 16 kHz voice out (HDemucs 'vocals' source)."""
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    sr = bundle.sample_rate
    x = _resample(x16, 16000, sr)
    mix = torch.from_numpy(np.stack([x, x]))[None]  # [1, 2, T]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with gpu_stage("s02_isolate", budget_gb):
        model = bundle.get_model().to(device).eval()
        vocals_idx = model.sources.index("vocals")
        ref = mix.mean(1)
        mean, std = ref.mean(), ref.std() + 1e-8
        mix_n = (mix - mean) / std
        seg = int(segment_s * sr)
        overlap = seg // 10
        total = mix_n.shape[-1]
        out = torch.zeros(1, 2, total)
        weight = torch.zeros(total)
        start = 0
        while start < total:
            end = min(total, start + seg)
            chunk = mix_n[..., start:end].to(device)
            with torch.no_grad():
                est = model(chunk)[0, vocals_idx].cpu()  # [2, n]
            n = end - start
            w = torch.ones(n)
            if start > 0:
                w[:overlap] = torch.linspace(0, 1, overlap)
            if end < total:
                w[-overlap:] = torch.linspace(1, 0, overlap)
            out[0, :, start:end] += est * w
            weight[start:end] += w
            if end == total:
                break
            start = end - overlap
        voice = (out[0] / weight.clamp_min(1e-6)) * std + mean
        del model
    return _resample(voice.mean(0).numpy(), sr, 16000)


def run(job: Job) -> dict:
    ingest = job.read_json("ingest.json")
    snr = float(ingest["snrDb"])
    thr = job.cfg.ingest.isolate_below_snr_db
    info = {"isolated": False, "snrDb": snr, "thresholdDb": thr}
    if needs_isolation(snr, thr):
        x, sr = sf.read(job.path("audio16k.wav"), dtype="float32")
        budget = job.cfg.gpu.stage_max_gb.get("s02_isolate", job.cfg.gpu.default_max_gb)
        voice = separate_vocals(x, job.cfg.ingest.isolate_segment_s, budget)[: x.size]
        voice = np.pad(voice, (0, x.size - voice.size))
        sf.write(job.path(VOICE_WAV), voice, sr, subtype="FLOAT")
        info.update(isolated=True, model="HDEMUCS_HIGH_MUSDB_PLUS")
        job.log(f"[s02] SNR {snr:.1f} dB < {thr} dB: voice separated")
    job.write_json("isolate.json", info)
    return info


STAGE = Stage(
    name="s02_isolate",
    run=run,
    outputs=["isolate.json"],
    config_keys=["ingest", "gpu"],
    depends=["s01_ingest"],
    full_only=True,
)

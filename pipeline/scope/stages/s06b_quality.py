"""s06b_quality: how sure each live readout is (scope.quality). Changes no measurement; adds a "+-" for each.

- Pitch: a second, independent tracker (transparency.pitch_crosscheck) runs on the same audio, guest regions,
  range and octave clean-up. The "+-" beside the pitch readout is the median disagreement of the two trackers
  over the frames the readout is smoothed over (display.smooth_window_s; the clip-wide median when fewer than
  transparency.min_samples of them were measured by both).
  The guest's baseline gets a block-bootstrap interval.
- Lens tilt and mouth motion: robust scatter (1.4826 x MAD) of the raw per-frame value around the smoothed
  value on screen, in the same window. Fast real movement counts as scatter, so this errs on the wide side.
- Head yaw: share of face frames turned further than transparency.high_yaw_deg, where 2-D angles shrink.

Outputs: quality.npz (disp_pitch_unc_hz, disp_tilt_unc_deg, disp_mouth_unc_px_fr) and quality.json (clip stats).
"""

from __future__ import annotations

import numpy as np
import soundfile as sf

from scope import quality as q
from scope.job import Job, Stage
from scope.stages.s06_audio import drop_islands, region_mask, remove_octave_jumps, track_pitch


def crosscheck_tracker(primary: str, choice: str) -> str:
    if choice != "auto":
        return choice
    return "parselmouth" if primary == "pyin" else "pyin"


def _r(v: float | None, nd: int = 2) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def run(job: Job) -> dict:
    tc, ac, fc = job.cfg.transparency, job.cfg.audio, job.cfg.face
    ingest = job.read_json("ingest.json")
    fps, nf = ingest["fps"], ingest["numFrames"]
    a = job.read_json("audio.json")
    ch = job.read_npz("face_channels.npz")
    mo = job.read_npz("motion.npz")
    disp = job.read_npz("audio_display.npz")
    cuts = sorted(job.read_json("shots_raw.json")["cuts"])
    hop, n = a["hopS"], a["n"]
    half_frames = max(1, int(round(tc.noise_window_s / 2 * fps)))

    # ---------------------------------------------------------------- pitch: second tracker
    primary = np.array([np.nan if v is None else v for v in a["f0Hz"]], float)
    primary_name = a.get("pitchTracker", ac.pitch_tracker)
    cross_name = crosscheck_tracker(primary_name, tc.pitch_crosscheck)
    x, sr = sf.read(job.path("audio16k.wav"), dtype="float32")
    mask = region_mask(n, hop, [(r["startS"], r["endS"]) for r in a["guestRegions"]])
    cross = track_pitch(cross_name, x, sr, hop, n, a["pitchFloorHz"], a["pitchCeilingHz"])
    cross[~mask] = np.nan
    cross, _ = remove_octave_jumps(cross, ac.octave_jump_ratio, max(1, int(round(ac.octave_window_s / hop))),
                                   ac.octave_step_ratio, None)
    cross, _ = drop_islands(cross, max(1, int(round(ac.octave_island_max_s / hop))),
                            max(1, int(round(ac.octave_island_context_s / hop))), ac.octave_step_ratio)
    agree = q.agreement(primary, cross, tc.agree_within_pct)
    fallback = agree["medianAbsDiff"] if agree["medianAbsDiff"] is not None else np.nan
    centres = np.round(np.arange(nf) / fps / hop).astype(int)
    # the readout is a median over display.smooth_window_s, so its "+-" looks at the same frames
    pitch_half = max(1, int(round(job.cfg.display.smooth_window_s / 2 / hop)))
    pitch_unc = q.local_abs_diff(primary, cross, centres, pitch_half, tc.min_samples, fallback)
    pitch_unc[~np.isfinite(disp["disp_pitch_hz"])] = np.nan
    block_hops = max(1, int(round(tc.bootstrap_block_s / hop)))
    base_ci = q.baseline_ci(primary, block_hops, tc.bootstrap_samples, tc.ci)
    cross_base = float(np.nanmedian(cross)) if np.isfinite(cross).any() else None

    # ---------------------------------------------------------------- face readouts: local scatter
    conf = np.nan_to_num(ch["landmark_conf"], nan=0.0)
    face_ok = conf >= fc.min_landmark_conf
    tilt_raw = np.where(face_ok, ch["lens_tilt_deg"], np.nan)
    tilt_unc = q.local_spread(tilt_raw, ch["disp_tilt_deg"], half_frames, cuts, tc.min_samples)
    mouth_unc = q.local_spread(mo["mouth_flow_px_fr"], mo["disp_mouth_px_fr"], half_frames, cuts, tc.min_samples)
    yaw = ch["head_yaw_deg"]
    seen = np.isfinite(yaw)
    high_yaw = float((np.abs(yaw[seen]) > tc.high_yaw_deg).mean() * 100) if seen.any() else None

    np.savez(job.path("quality.npz"), disp_pitch_unc_hz=pitch_unc.astype(np.float32),
             disp_tilt_unc_deg=tilt_unc.astype(np.float32), disp_mouth_unc_px_fr=mouth_unc.astype(np.float32))

    result = {
        "pitch": {
            "tracker": primary_name,
            "crosscheck": cross_name,
            "agreeWithinPct": tc.agree_within_pct,
            **agree,
            "baselineHz": a["baselineHz"],
            "baselineCi": None if base_ci is None else [round(base_ci[0], 1), round(base_ci[1], 1)],
            "crosscheckBaselineHz": _r(cross_base, 1),
            "medianUncHz": _r(np.nanmedian(pitch_unc) if np.isfinite(pitch_unc).any() else None, 1),
        },
        "tilt": {
            "framesWithFace": int(face_ok.sum()),
            "medianUncDeg": _r(np.nanmedian(tilt_unc) if np.isfinite(tilt_unc).any() else None, 2),
            "highYawPct": _r(high_yaw, 1),
            "highYawDeg": tc.high_yaw_deg,
        },
        "mouth": {
            "medianUncPxFr": _r(np.nanmedian(mouth_unc) if np.isfinite(mouth_unc).any() else None, 2),
            "medianPxFr": _r(np.nanmedian(mo["disp_mouth_px_fr"]) if np.isfinite(mo["disp_mouth_px_fr"]).any()
                             else None, 2),
        },
        "ci": tc.ci,
        "bootstrapSamples": tc.bootstrap_samples,
        "bootstrapBlockS": tc.bootstrap_block_s,
        "noiseWindowS": tc.noise_window_s,
    }
    job.write_json("quality.json", result)
    if job.debug:
        _plot(job, primary, cross, hop, pitch_unc, tilt_unc, ch["disp_tilt_deg"], fps, result)
    return {"crosscheck": cross_name, "agreePct": agree["agreePct"], "baselineCi": result["pitch"]["baselineCi"],
            "tiltUncDeg": result["tilt"]["medianUncDeg"], "highYawPct": result["tilt"]["highYawPct"]}


def _plot(job: Job, primary, cross, hop, pitch_unc, tilt_unc, tilt_disp, fps, result) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_a = np.arange(primary.size) * hop
    t_v = np.arange(tilt_disp.size) / fps
    fig, ax = plt.subplots(3, 1, figsize=(18, 8), sharex=True)
    p = result["pitch"]
    ax[0].plot(t_a, primary, ".", ms=1.5, color="#7fae2e", label=p["tracker"])
    ax[0].plot(t_a, cross, ".", ms=1.5, color="#5b8bd6", alpha=0.6, label=p["crosscheck"])
    if p["baselineCi"]:
        ax[0].axhspan(*p["baselineCi"], color="#999", alpha=0.25, lw=0, label="baseline 95% interval")
    ax[0].set_ylabel("F0 Hz")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_title(f"pitch trackers agree within {p['agreeWithinPct']}% on {p['agreePct']}% of "
                    f"{p['jointFrames']} frames; median diff {p['medianAbsDiff']} Hz")
    ax[1].plot(t_v, pitch_unc, color="#5b8bd6", lw=0.8)
    ax[1].set_ylabel("pitch +- Hz")
    ax[2].plot(t_v, tilt_disp, color="#222", lw=0.8)
    ax[2].fill_between(t_v, tilt_disp - tilt_unc, tilt_disp + tilt_unc, color="#d68d6e", alpha=0.4, lw=0)
    ax[2].set_ylabel("lens tilt deg (+-)")
    ax[2].set_xlabel("source time (s)")
    fig.tight_layout()
    fig.savefig(job.debug_dir / "s06b_quality.png", dpi=90)
    plt.close(fig)


STAGE = Stage(
    name="s06b_quality",
    run=run,
    outputs=["quality.json", "quality.npz"],
    config_keys=["transparency.pitch_crosscheck", "transparency.agree_within_pct", "transparency.noise_window_s",
                 "transparency.min_samples", "transparency.bootstrap_samples", "transparency.bootstrap_block_s",
                 "transparency.ci", "transparency.high_yaw_deg", "audio", "face.min_landmark_conf",
                 "display.smooth_window_s"],
    depends=["s01_ingest", "s04_shots", "s07_guest", "s08_motion", "s06_audio"],
)

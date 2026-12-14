"""s15 pack: assemble analysis.json + tracks.f32, validate against schema.py, write the clip bundle and check sheet.

Bundle: out/<clip-id>/ with analysis.json, tracks.f32, video.mp4 (the working copy: the frame index
every measurement uses) and freeze/NN.png. The web player opens ?clip=<clip-id>; Remotion copies the same folder.

Check sheet: debug/<clip-id>/check.html, one page with the debug plots, every evidence item, the cards, and each
close-up's crop with its overlay, so a person can check the picks against the numbers.

Outputs: analysis.json, tracks.f32 (cache), out/<clip-id>/...
"""

from __future__ import annotations

import html
import math
import shutil

import numpy as np

from scope import quality as q
from scope.channels import channels_for
from scope.job import Job, Stage
from scope.schema import Analysis
from scope.stages.s11_candidates import KINDS
from scope.tracks import Tracks


def _num(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else round(float(v), 2)


def clamp_spans(items: list[dict], dur: float) -> list[dict]:
    """Clamp startS/endS/atS to the video's end. The audio track can run a few ms past the last frame (17.070 s of
    audio on a 17.067 s video), so a word, turn or quiet interval at the very end would otherwise fail validation."""
    out = []
    for it in items:
        it = dict(it)
        for k in ("startS", "endS", "atS"):
            if k in it and it[k] is not None and it[k] > dur:
                it[k] = dur
        out.append(it)
    return out


def with_slow_clips(job: Job, close_ups: list[dict]) -> list[dict]:
    """Full profile: attach s14b's interpolated lead-in frames (display only) to each close-up."""
    if job.cfg.profile != "full" or not job.cfg.slowmo.enabled:
        return close_ups
    clips = job.read_json("slowmo.json")["closeUps"]
    return [{**c, "slowClip": clips[str(c["index"])]} if str(c["index"]) in clips else c for c in close_ups]


def build_tracks(job: Job, nf: int) -> Tracks:
    names = channels_for(job.cfg.profile)
    tr = Tracks.empty(names, nf)
    sources = {**job.read_npz("face_channels.npz"), **job.read_npz("motion.npz"), **job.read_npz("body.npz"),
               **job.read_npz("audio_display.npz"), **job.read_npz("quality.npz")}
    if job.cfg.profile == "full":
        sources.update(job.read_npz("glasses.npz"))
    missing = [n for n in names if n not in sources]
    if missing:
        raise RuntimeError(f"no stage wrote channels {missing} for profile {job.cfg.profile}")
    for n in names:
        if n in sources and sources[n].shape == (nf,):
            tr[n] = sources[n]
    # The player hides the face overlay and readouts where a display channel is NaN, so the confidence cut-off
    # (face.min_landmark_conf) is applied here, in config, not in the player.
    low = ~(np.nan_to_num(tr["landmark_conf"], nan=0.0) >= job.cfg.face.min_landmark_conf)
    for n in ("disp_tilt_deg", "disp_mouth_px_fr", "disp_tilt_unc_deg", "disp_mouth_unc_px_fr"):
        if n in names:
            col = tr[n].copy()
            col[low] = np.nan
            tr[n] = col
    return tr


def _at(col: np.ndarray, t: float, fps: float, fallback: float | None) -> float | None:
    k = min(max(int(round(t * fps)), 0), col.size - 1)
    v = float(col[k])
    return round(v, 2) if math.isfinite(v) else fallback


def with_stats(job: Job, evidence: list[dict], found: dict[str, int], minutes: float, fps: float) -> list[dict]:
    """Per evidence item: how many moments of its kind the clip has (base rate) and how sure its headline
    number is: +- for pitch (tracker disagreement) and lens tilt (local scatter), a bootstrap interval for the
    brow-raise score (which stretch of the interview the guest's own baseline came from)."""
    tc = job.cfg.transparency
    qual = job.read_json("quality.json")
    qn = job.read_npz("quality.npz")
    brow = job.read_npz("face_channels.npz")["brow_raise"].astype(float)
    block = max(1, int(round(tc.bootstrap_block_s * fps)))
    out = []
    for i, e in enumerate(evidence):
        kind = e["cueKind"]
        count = max(int(found.get(kind, 0)), 1)
        st: dict = {"kindCount": count, "kindPerMin": q.per_minute(count, minutes)}
        if kind == "pitch_peak":
            st["plusMinus"] = _at(qn["disp_pitch_unc_hz"], e["atS"], fps, qual["pitch"]["medianAbsDiff"])
        elif kind == "head_tilt":
            st["plusMinus"] = _at(qn["disp_tilt_unc_deg"], e["atS"], fps, qual["tilt"]["medianUncDeg"])
        elif kind == "brow_raise":
            peak = _at(brow, e["atS"], fps, None)
            rng = None if peak is None else q.zscore_range(brow, peak, block, tc.bootstrap_samples, tc.ci, seed=i)
            if rng is not None:
                st["rangeLo"], st["rangeHi"] = round(rng[0], 1), round(rng[1], 1)
        out.append({**e, "stats": {k: v for k, v in st.items() if v is not None}})
    return out


def transparency(job: Job, cand: dict, minutes: float) -> dict:
    tc = job.cfg.transparency
    on = bool(job.transparency)
    qual = job.read_json("quality.json")
    p, t, m = qual["pitch"], qual["tilt"], qual["mouth"]
    ci = p["baselineCi"] or [None, None]
    kinds = [k for k in KINDS if cand["found"].get(k, 0) or cand["counts"].get(k, 0)]
    return {
        "showUncertainty": tc.show_uncertainty or on,
        "showBaseRates": tc.show_base_rates or on,
        "showAboutScreen": tc.show_about_screen or on,
        "aboutScreenS": tc.about_screen_s,
        "ci": tc.ci,
        "guestSpeechMin": round(minutes, 2),
        "pitch": {"tracker": p["tracker"], "crosscheck": p["crosscheck"], "agreeWithinPct": p["agreeWithinPct"],
                  "agreePct": p["agreePct"], "jointFrames": p["jointFrames"], "medianAbsDiffHz": p["medianAbsDiff"],
                  "baselineLoHz": ci[0], "baselineHiHz": ci[1]},
        "face": {"tiltMedianUncDeg": t["medianUncDeg"], "mouthMedianUncPxFr": m["medianUncPxFr"],
                 "highYawPct": t["highYawPct"], "highYawDeg": t["highYawDeg"]},
        "baseRates": [{"cueKind": k, "found": int(cand["found"].get(k, 0)), "shown": int(cand["counts"].get(k, 0)),
                       "perMin": q.per_minute(int(cand["found"].get(k, 0)), minutes)} for k in kinds],
    }


def build_analysis(job: Job, tracks: Tracks) -> Analysis:
    if not job.question:
        raise RuntimeError("no question for this clip: pass --question \"...\" (it is shown in the header)")
    ingest = job.read_json("ingest.json")
    guest = job.read_json("guest.json")
    audio = job.read_json("audio.json")
    words = job.read_json("transcript.json")["words"]
    face = job.read_json("face.json")
    cu = job.read_json("closeups.json")
    peaks = audio["wordPeakF0Hz"]
    dur = float(ingest["durationS"])
    cand = job.read_json("candidates.json")
    minutes = q.guest_minutes(guest["guestTurns"])
    evidence = with_stats(job, clamp_spans(cand["evidence"], dur), cand["found"], minutes, ingest["fps"])
    data = {
        "source": {"file": "video.mp4", "durationS": ingest["durationS"], "fps": ingest["fps"],
                   "width": ingest["width"], "height": ingest["height"],
                   **({"credit": job.credit} if job.credit else {})},
        "question": job.question,
        "guest": {"speakerId": guest["guestSpeakerId"], "faceTrackId": int(guest.get("guestIdentity", 0)),
                  "pitchBaselineHz": audio["baselineHz"], "pronoun": job.pronoun},
        "tracksMeta": tracks.meta().model_dump(by_alias=True),
        "words": clamp_spans([{"text": w["text"], "startS": w["startS"], "endS": w["endS"],
                               "speakerId": guest["wordSpeakers"][i], "peakF0Hz": _num(peaks[i]),
                               "syllables": w.get("syllables", 0), "isHedge": w.get("isHedge"),
                               "isDisfluency": w.get("isDisfluency")} for i, w in enumerate(words)], dur),
        "turns": clamp_spans([{"speakerId": t["speakerId"], "startS": t["startS"], "endS": t["endS"]}
                              for t in guest["turns"]], dur),
        "quietIntervals": clamp_spans(audio["quietIntervals"], dur),
        "shots": clamp_spans([{"startS": s["startS"], "endS": s["endS"], "kind": s["kind"]} for s in face["shots"]],
                             dur),
        "audio": {"hopS": 0.01,
                  "quietRule": {"belowDbfs": job.cfg.audio.quiet_dbfs, "minS": job.cfg.audio.quiet_min_s},
                  "f0Hz": [_num(v) for v in audio["f0Hz"]],
                  "levelDbfs": [round(float(v), 1) for v in audio["levelDbfs"]],
                  "syllableRate": [round(float(v), 2) for v in audio["syllableRate"]]},
        "evidence": evidence,
        "events": cu["events"],
        "closeUps": with_slow_clips(job, cu["closeUps"]),
        "final": cu["final"],
        "timing": {"resumeRampS": job.cfg.closeups.resume_ramp_s, "overlayDrawS": job.cfg.closeups.overlay_draw_s,
                   "crossfadeS": job.cfg.export.crossfade_s, "finalScreenS": job.cfg.export.final_screen_s},
        "transparency": transparency(job, cand, minutes),
    }
    return Analysis.model_validate(data)


def check_sheet(job: Job, a: Analysis) -> str:
    e = html.escape
    debug_imgs = sorted(p.name for p in job.debug_dir.glob("*.png") if not p.name.startswith("s14_closeup_"))
    rows = "".join(f"<tr><td>{x.id}</td><td>{x.cue_kind}</td><td>{x.at_s:.2f}</td><td>{e(str(x.metrics))}</td></tr>"
                   for x in a.evidence)
    cards = "".join(f"<tr><td>{c.at_s:.2f}</td><td>{c.category}</td><td>{e(c.title)}</td><td>{e(c.body)}</td>"
                    f"<td>{', '.join(c.evidence_ids)}</td></tr>" for c in a.events)
    cus = "".join(
        f"<div class='cu'><img src='s14_closeup_{c.index:02d}.png'><p><b>{c.index:02d} {e(c.title)}</b> · "
        f"{c.at_s:.2f}→{c.freeze_s:.2f} s · slow {c.slow_rate}× · {c.overlay.kind} · {e(c.metric.value)} "
        f"({e(c.metric.label)})<br>“{e(c.quote)}”<br>{e(c.observation)}<br><i>{e(c.possible_meaning)}</i>"
        f"<br>evidence {', '.join(c.evidence_ids)}</p></div>" for c in a.close_ups)
    f = a.final
    imgs = "".join(f"<figure><img src='{n}'><figcaption>{n}</figcaption></figure>" for n in debug_imgs)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Check sheet {job.clip_id}</title>
<style>body{{font:14px Inter,system-ui,sans-serif;background:#181B1F;color:#eee;margin:24px}}
table{{border-collapse:collapse;margin:12px 0}}td{{border-top:1px solid #333;padding:4px 8px;vertical-align:top}}
img{{max-width:100%}}.cu{{display:inline-block;width:46%;margin:8px;vertical-align:top}}h2{{color:#A9D952}}
figure{{margin:12px 0}}</style></head><body>
<h1>Check sheet · {e(job.clip.name)}</h1><p>Question: {e(a.question)} · guest {a.guest.speaker_id} ·
pitch baseline {a.guest.pitch_baseline_hz} Hz · {a.source.duration_s:.2f} s @ {a.source.fps} fps</p>
<h2>Final result</h2><p>Verdict: <b>{f.lie_verdict}</b> · {e(f.stance_question)} → <b>{e(f.stance_answer)}</b><br>
{e(f.stance_summary)}<br>Pull quote ({f.pull_quote.at_s:.2f} s): “{e(f.pull_quote.text)}”</p>
<h2>Close-ups</h2>{cus}
<h2>Event cards</h2><table>{cards}</table>
<h2>Evidence</h2><table>{rows}</table>
<h2>Debug plots</h2>{imgs}</body></html>"""


def run(job: Job) -> dict:
    ingest = job.read_json("ingest.json")
    tracks = build_tracks(job, ingest["numFrames"])
    a = build_analysis(job, tracks)
    a.write(job.path("analysis.json"))
    tracks.write(job.path("tracks.f32"))

    out = job.cfg.resolve(job.cfg.paths.out) / job.clip_id
    if out.exists():
        shutil.rmtree(out)
    (out / "freeze").mkdir(parents=True)
    shutil.copy2(job.path("analysis.json"), out / "analysis.json")
    shutil.copy2(job.path("tracks.f32"), out / "tracks.f32")
    shutil.copy2(job.path("working.mp4"), out / "video.mp4")
    for p in sorted(job.path("freeze").glob("*.png")):
        shutil.copy2(p, out / "freeze" / p.name)
    for c in a.close_ups:
        if c.slow_clip is not None:
            for rel in [*c.slow_clip.frames, *(c.slow_clip.detail or [])]:
                q = out / rel
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(job.path(rel), q)
    if job.debug:
        (job.debug_dir / "check.html").write_text(check_sheet(job, a), encoding="utf-8")
    nan = float(np.isnan(tracks.data).mean())
    return {"bundle": str(out.relative_to(job.cfg.resolve(job.cfg.paths.out).parent).as_posix()),
            "channels": len(tracks.names), "frames": tracks.num_frames, "nanFraction": round(nan, 3),
            "events": len(a.events), "closeUps": len(a.close_ups)}


STAGE = Stage(
    name="s15_pack",
    run=run,
    outputs=["analysis.json", "tracks.f32"],
    config_keys=["profile", "paths.out", "audio.quiet_dbfs", "audio.quiet_min_s", "face.min_landmark_conf",
                 "closeups.resume_ramp_s", "closeups.overlay_draw_s", "export.crossfade_s", "export.final_screen_s",
                 "slowmo.enabled", "transparency"],
    depends=["s01_ingest", "s03_transcript", "s07_guest", "s08_motion", "s09_creases", "s10_body", "s06_audio",
             "s06b_quality", "s11_candidates", "s14_closeups", "s14b_slowmo"],
    job_keys=["question", "pronoun", "credit", "transparency"],
)

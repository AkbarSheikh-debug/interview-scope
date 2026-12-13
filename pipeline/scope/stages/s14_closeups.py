"""s14 close-ups: turn the editorial picks into timed close-ups with crops, overlays, metrics and freeze stills.

For each close-up:
- freeze frame: the frame inside the evidence span where its signal peaks (brow score, tilt away from the
  guest's median, smile, open palms, the pitch peak), with usable landmarks for face cues;
- atS: freezeS minus `closeups.lead_in_s` (the slow-motion lead-in), slowRate from `closeups.slow_rate`;
- crop: the region's landmarks, padded by `crop_padding`, at the source aspect, zoom = frame height / crop
  height clamped to [zoom_min, zoom_max];
- overlay, from the landmarks on the freeze frame: crease curves offset above the brows (fast-profile
  fallback, `crease_offsets_eye_widths`), the line between the lens (eye-contour) centres with a horizontal
  reference and an arc, the outer lip contour, or the hand skeletons;
- metric and chart: from the cited evidence's numbers (code, never the LLM);
- freeze still: PNG of that frame from the untouched original file, native resolution.
Event cards get their times from their anchor quotes; the pull quote from where it is spoken.

Outputs: closeups.json {closeUps, events, final, freezeFrames}, freeze/NN.png; debug: s14_closeup_NN.png and
s14_closeups.png (each crop with its overlay drawn).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from scope import annotations
from scope.editorial.context import Context
from scope.editorial.model import RawCloseUp, RawOutput
from scope.job import Job, Stage
from scope.schema import CloseUp, EventCard, FinalResult
from scope.stages.s12_editorial import context_from_job
from scope.video import read_frames

# MediaPipe face mesh indices. "l" = the brow / eye on the image's left.
BROW_L = (70, 63, 105, 66, 107)
BROW_R = (336, 296, 334, 293, 300)
EYE_CORNERS = ((33, 133), (362, 263))
EYES = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
        263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
OUTER_LIP = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61)
HAND_CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20),
               (5, 9, 13, 17))
VISUAL = ("brow_raise", "head_tilt", "smile", "open_hands")  # cues with a drawn overlay, in priority order
OVERLAY = {"brow_raise": "creases", "head_tilt": "lensLine", "smile": "lipContour", "open_hands": "handsSplit"}
REGION = {"brow_raise": "forehead", "head_tilt": "eyes", "smile": "mouth", "open_hands": "upper_body"}
CAPTION = {"creases": "Forehead contours", "lensLine": "Line between lenses", "lipContour": "Outer lip contours",
           "handsSplit": "Hand landmarks", "pitch_peak": "Voice pitch", "repetition": "Phrase repetition",
           "pause": "Pause", "hedge": "Qualifying words", "topic_shift": "Change of subject"}
CHART = {"head_tilt": "lensTilt", "smile": "mouthMotion"}
OVERLAY_REGION = {"creases": "forehead", "lensLine": "eyes", "lipContour": "mouth", "handsSplit": "upper_body"}
REGION_POINTS = {"forehead": (*BROW_L, *BROW_R, 10, 151), "eyes": (*EYES, *BROW_L, *BROW_R, 1), "mouth": OUTER_LIP}


# ------------------------------------------------------------------------------------------ geometry


def crop_box(pts: np.ndarray, W: int, H: int, padding: float, zmin: float, zmax: float) -> tuple[list[float], float]:
    """[x, y, w, h] at the frame's aspect around pts (padded), and its zoom = H / h, clamped."""
    x0, y0 = np.nanmin(pts, axis=0)
    x1, y1 = np.nanmax(pts, axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = (x1 - x0) * (1 + padding), (y1 - y0) * (1 + padding)
    need_h = max(h, w * H / W, 1.0)
    zoom = float(np.clip(H / need_h, zmin, zmax))
    ch, cw = H / zoom, W / zoom
    x = float(np.clip(cx - cw / 2, 0, W - cw))
    y = float(np.clip(cy - ch / 2, 0, H - ch))
    return [round(x, 1), round(y, 1), round(cw, 1), round(ch, 1)], round(zoom, 2)


def _up(eye_l: np.ndarray, eye_r: np.ndarray) -> np.ndarray:
    """Unit vector pointing up the face (perpendicular to the eye line), in image coordinates."""
    d = eye_r - eye_l
    d = d / (np.linalg.norm(d) or 1.0)
    return np.array([d[1], -d[0]])


def eye_width(lm: np.ndarray) -> float:
    return float(np.mean([np.linalg.norm(lm[a] - lm[b]) for a, b in EYE_CORNERS]))


def crease_lines(lm: np.ndarray, eye_l: np.ndarray, eye_r: np.ndarray,
                 offsets: tuple[float, float]) -> list[np.ndarray]:
    """Fast-profile creases: each brow's upper contour shifted up by offset x eye width."""
    up, ew = _up(eye_l, eye_r), eye_width(lm)
    return [lm[list(brow)] + up * (o * ew) for o in offsets for brow in (BROW_L, BROW_R)]


def measured_creases(creases: dict[str, list], f: int) -> list[np.ndarray] | None:
    """Full profile: the ridge-filter crease curves s09 found on frame f (top to bottom), if two or more."""
    curves = creases.get(str(f)) or []
    if len(curves) < 2:
        return None
    lines = [np.asarray(c, np.float64) for c in curves]
    return sorted(lines, key=lambda c: -float(c[:, 1].mean()))  # lowest first, like the fallback's order


def lens_geometry(eye_l: np.ndarray, eye_r: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Line through both lens centres, a dashed horizontal from the left one, and the arc between them."""
    d = eye_r - eye_l
    theta = math.atan2(d[1], d[0])  # + = clockwise on screen (y down)
    r = float(np.linalg.norm(d))
    horiz = np.array([eye_l, eye_l + [r, 0.0]])
    a = np.linspace(0.0, theta, 16)
    arc = eye_l + 0.45 * r * np.stack([np.cos(a), np.sin(a)], axis=1)
    return [np.array([eye_l, eye_r]), horiz, arc], math.degrees(theta)


def _pl(lines: list[np.ndarray]) -> list[list[tuple[float, float]]]:
    return [[(round(float(x), 1), round(float(y), 1)) for x, y in line] for line in lines]


def _pt(p: np.ndarray) -> tuple[float, float]:
    return (round(float(p[0]), 1), round(float(p[1]), 1))


# ------------------------------------------------------------------------------------------ frames


def peak_frame(e: dict, fps: float, nf: int, ch: dict, body: dict, audio: dict, ok: np.ndarray) -> int:
    """The frame where the evidence's signal peaks inside its span (face cues: only frames with landmarks)."""
    a = max(0, int(math.floor(e["startS"] * fps)))
    b = min(nf - 1, max(a, int(math.ceil(e["endS"] * fps))))
    idx = np.arange(a, b + 1)
    k = e["cueKind"]
    sig: np.ndarray | None = None
    if k == "brow_raise":
        sig = ch["brow_raise"][idx]
    elif k == "head_tilt":
        sig = np.abs(ch["lens_tilt_deg"][idx] - np.nanmedian(ch["lens_tilt_deg"][ok]))
    elif k == "smile":
        sig = ch["smile"][idx]
    elif k == "open_hands":
        sig = body["palms_open_score"][idx]
    elif k == "pitch_peak":
        hop = audio["hopS"]
        f0 = np.array([np.nan if v is None else v for v in audio["f0Hz"]], float)
        i0, i1 = int(e["startS"] / hop), int(e["endS"] / hop) + 1
        seg = f0[i0:i1]
        if np.isfinite(seg).any():
            return int(min(nf - 1, round((i0 + int(np.nanargmax(seg))) * hop * fps)))
    if sig is not None:
        good = ok[idx] & np.isfinite(sig) if k != "open_hands" else np.isfinite(sig)
        if good.any():
            s = np.where(good, sig, -np.inf)
            return int(idx[int(np.argmax(s))])
    f = int(min(nf - 1, round(e["atS"] * fps)))
    if not ok[f]:  # nearest frame with landmarks, within 1 s
        near = [j for j in range(max(0, f - int(fps)), min(nf, f + int(fps) + 1)) if ok[j]]
        if near:
            f = min(near, key=lambda j: abs(j - f))
    return f


def hands_on(rgb: np.ndarray, face: tuple[float, float, float], search_w: float) -> list[np.ndarray]:
    """Hand landmarks near the guest on one still (MediaPipe IMAGE mode), like s10's filter."""
    import mediapipe as mp

    from scope.assets import ensure

    v = mp.tasks.vision
    opts = v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure("hand_landmarker"))),
                                   running_mode=v.RunningMode.IMAGE, num_hands=4)
    H, W = rgb.shape[:2]
    fx_c, fy, fw = face
    with v.HandLandmarker.create_from_options(opts) as hl:
        res = hl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    out = []
    for hand in res.hand_landmarks:
        pts = np.array([(p.x * W, p.y * H) for p in hand])
        if abs(pts[0, 0] - fx_c) <= search_w * fw and pts[0, 1] >= fy:
            out.append(pts)
    return out


# ------------------------------------------------------------------------------------------ texts


def metric_for(items: list[dict]) -> dict:
    """The big number: pitch if cited (the reel's close-up 01), else the primary cue's own number."""
    by = {e["cueKind"]: e for e in items}
    if "pitch_peak" in by:
        m = by["pitch_peak"]["metrics"]
        return {"value": f"{m['peakF0Hz']} Hz", "label": f"Peak pitch on “{m['word']}”"}
    e = items[0]
    m, k = e["metrics"], e["cueKind"]
    if k == "brow_raise":
        return {"value": f"{m['browRaiseSd']} SD", "label": "Brow raise vs. own median"}
    if k == "head_tilt":
        return {"value": f"{m['tiltDeg']}°", "label": "Tilt of the line between lenses"}
    if k == "smile":
        return {"value": str(m["smileScore"]), "label": "Smile score"}
    if k == "open_hands":
        return {"value": str(m["palmsOpenScore"]), "label": "Open-palm score"}
    if k == "repetition":
        return {"value": f"{m['count']}×", "label": f"“{m['phrase']}”"}
    if k == "pause":
        return {"value": f"{m['pauseS']} s", "label": f"Silence before “{m['wordAfter']}”"}
    if k == "hedge":
        return {"value": f"“{m['phrase']}”", "label": "Qualifier" if m.get("type") == "qualifier" else "Hedge"}
    return {"value": f"“{m['firstWords']}”", "label": "New answer" if m.get("type") == "answer start" else
            "New subject"}


# ------------------------------------------------------------------------------------------ stage


def build_closeup(job: Job, k: int, raw: RawCloseUp, ctx: Context, data: dict) -> tuple[dict, int]:
    cc, fc = job.cfg.closeups, job.cfg.face
    fps, nf, W, H, dur = data["fps"], data["nf"], data["W"], data["H"], data["dur"]
    ch, lm_all, ok = data["ch"], data["lm"], data["ok"]
    items = [ctx.by_id[i] for i in raw.evidence_ids if i in ctx.by_id]
    kinds = [e["cueKind"] for e in items]
    visual = next((v for v in VISUAL if v in kinds), None)
    # open hands next to a smile go in the wider view, not the overlay (reel close-up 05)
    if visual == "open_hands" and "smile" in kinds:
        visual = "smile"
    anchor_ev = next(e for e in items if e["cueKind"] == visual) if visual else items[0]
    f = peak_frame(anchor_ev, fps, nf, ch, data["body"], data["audio"], ok)
    review = data["reviews"].get(items[0]["id"])
    if review and abs(review.freeze_s - f / fps) > 1.0 + abs(review.nudge_frames) / fps:
        review = None  # the id now names a different moment (s11 renumbered): ignore the stale review
    if review and review.nudge_frames:
        f = int(np.clip(f + review.nudge_frames, 0, nf - 1))  # review mode: "Nudge freeze ±5 frames"
    freeze_s = f / fps
    lm = lm_all[f]
    has_lm = bool(ok[f]) and np.isfinite(lm).all()
    eye_l = np.array([ch["eye_l_x"][f], ch["eye_l_y"][f]])
    eye_r = np.array([ch["eye_r_x"][f], ch["eye_r_y"][f]])

    overlay: dict = {"kind": "none", "polylines": [], "labels": []}
    region = REGION.get(visual, items[0]["region"]) if visual else items[0]["region"]
    region_pts: np.ndarray | None = None
    if visual == "brow_raise" and has_lm:
        lines = measured_creases(data["creases"], f) or crease_lines(lm, eye_l, eye_r, cc.crease_offsets_eye_widths)
        overlay = {"kind": "creases", "polylines": _pl(lines),
                   "labels": [{"text": "CREASES", "at": _pt(lines[-1][-1])}]}
        region_pts = np.vstack([*lines, eye_l[None], eye_r[None]])
    elif visual == "head_tilt" and has_lm:
        lines, deg = lens_geometry(eye_l, eye_r)
        overlay = {"kind": "lensLine", "polylines": _pl(lines),
                   "labels": [{"text": f"{deg:+.1f}°", "at": _pt((eye_l + eye_r) / 2 - [0, 0.35 * np.linalg.norm(
                       eye_r - eye_l)])}]}
        region_pts = lm[[*EYES, *BROW_L, *BROW_R, 1]]  # eyes with brows and nose tip (reel: about 3.4x)
    elif visual == "smile" and has_lm:
        lip = lm[list(OUTER_LIP)]
        corner = lm[61] if lm[61, 0] < lm[291, 0] else lm[291]
        overlay = {"kind": "lipContour", "polylines": _pl([lip]),
                   "labels": [{"text": "CORNER", "at": _pt(corner)}, {"text": "LOWER LIP", "at": _pt(lm[17])}]}
        region_pts = lip
    elif visual == "open_hands":
        region = "upper_body"
    if review and review.region and review.region != region:  # review mode: "Switch region"
        region = review.region
        if OVERLAY_REGION.get(overlay["kind"]) != region:
            overlay = {"kind": "none", "polylines": [], "labels": []}
            region_pts = None
        if has_lm and region in REGION_POINTS:
            region_pts = lm[list(REGION_POINTS[region])]
    if region_pts is None:
        if has_lm:
            fpts = lm
        else:
            x, y, w, h = (ch[n][f] for n in ("face_x", "face_y", "face_w", "face_h"))
            fpts = np.array([[x, y], [x + w, y + h]]) if np.isfinite([x, y, w, h]).all() else \
                np.array([[W * 0.25, H * 0.1], [W * 0.75, H * 0.9]])
        if region == "upper_body":
            x0, y0 = np.nanmin(fpts, 0)
            x1, y1 = np.nanmax(fpts, 0)
            fw, fh = x1 - x0, y1 - y0
            region_pts = np.array([[x0 - 0.9 * fw, y0], [x1 + 0.9 * fw, y1 + 1.6 * fh]])
        else:
            region_pts = fpts
    box, zoom = crop_box(region_pts, W, H, cc.crop_padding, cc.zoom_min, cc.zoom_max)

    primary = items[0]["cueKind"]
    slow = min(cc.slow_rate.get(kd, 0.5) for kd in kinds) if kinds else cc.slow_rate.get(primary, 0.5)
    at_s = max(0.0, freeze_s - cc.lead_in_s)
    before, after = cc.chart_window_s
    chart_kind = CHART.get(visual or primary, "audioLevel")
    wider = None
    if "open_hands" in kinds and overlay["kind"] != "handsSplit" and visual != "open_hands":
        hands_ev = next(e for e in items if e["cueKind"] == "open_hands")
        wider = {"atS": round(hands_ev["atS"], 3), "label": "Both palms open"}
    caption = CAPTION.get(overlay["kind"]) if overlay["kind"] != "none" else CAPTION.get(primary, "Close-up")
    cu = {
        "index": k, "atS": round(at_s, 3), "freezeS": round(freeze_s, 3), "slowRate": slow,
        "freezeImage": f"freeze/{k:02d}.png", "region": region, "cropBox": box, "overlay": overlay,
        "caption": caption or "Close-up", "title": raw.title, "quote": raw.quote, "observation": raw.observation,
        "possibleMeaning": raw.possible_meaning, "metric": metric_for(items),
        "chart": {"kind": chart_kind, "windowS": [round(max(0.0, freeze_s - before), 3),
                                                  round(min(dur, freeze_s + after), 3)]},
        "holdS": cc.hold_s, "evidenceIds": raw.evidence_ids,
    }
    if wider:
        cu["widerView"] = wider
    cu["_zoom"], cu["_visual"], cu["_handsFace"] = zoom, visual, (
        float(np.nanmean(region_pts[:, 0])), float(np.nanmin(region_pts[:, 1])),
        float(ch["face_w"][f]) if np.isfinite(ch["face_w"][f]) else W * 0.2)
    _ = fc
    return cu, f


def draw(rgb: np.ndarray, cu: dict, width: int = 960) -> np.ndarray:
    """The crop with its overlay, as the player will show it (BGR, for debug PNGs)."""
    x, y, w, h = cu["cropBox"]
    crop = rgb[int(y): int(y + h), int(x): int(x + w)]
    s = width / max(1, crop.shape[1])
    img = cv2.cvtColor(cv2.resize(crop, (width, int(round(crop.shape[0] * s))), interpolation=cv2.INTER_CUBIC),
                       cv2.COLOR_RGB2BGR)
    lime, teal, orange = (82, 217, 169), (190, 200, 90), (110, 141, 214)
    col = lime if cu["overlay"]["kind"] == "creases" else teal
    for n, line in enumerate(cu["overlay"]["polylines"]):
        pts = np.array([((px - x) * s, (py - y) * s) for px, py in line], np.int32)
        if cu["overlay"]["kind"] == "lensLine" and n == 1:  # dashed horizontal
            for a, b in zip(pts[:-1], pts[1:], strict=False):
                for t in np.arange(0, 1, 0.1)[::2]:
                    p0, p1 = a + (b - a) * t, a + (b - a) * (t + 0.05)
                    cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (200, 200, 200), 2)
            continue
        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, tuple(int(v) for v in p), 3, col, -1, cv2.LINE_AA)
    for lab in cu["overlay"]["labels"]:
        px, py = (lab["at"][0] - x) * s, (lab["at"][1] - y) * s
        cv2.putText(img, lab["text"], (int(px) + 6, int(py) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, orange, 2, cv2.LINE_AA)
    zoom = cu.get("_zoom")
    cv2.putText(img, f"{cu['index']:02d}  {cu['title']}  {zoom}x CROP  freeze {cu['freezeS']:.2f}s  "
                     f"{cu['metric']['value']}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                cv2.LINE_AA)
    return img


def run(job: Job) -> dict:
    ingest = job.read_json("ingest.json")
    fps, nf, W, H, dur = ingest["fps"], ingest["numFrames"], ingest["width"], ingest["height"], ingest["durationS"]
    raw = RawOutput.model_validate(job.read_json("editorial.json")["output"])
    ctx = context_from_job(job)
    ch = job.read_npz("face_channels.npz")
    lm = np.load(job.path("guest_landmarks.npy"), mmap_mode="r")
    conf = np.nan_to_num(ch["landmark_conf"], nan=0.0)
    data = {"fps": fps, "nf": nf, "W": W, "H": H, "dur": dur, "ch": ch, "lm": lm,
            "ok": conf >= job.cfg.face.min_landmark_conf, "body": job.read_npz("body.npz"),
            "creases": job.read_json("creases.json")["frames"] if job.cfg.profile == "full" else {},
            "audio": job.read_json("audio.json"),
            "reviews": annotations.load(job.cfg.resolve(job.cfg.paths.annotations), job.clip_id)}

    built = [build_closeup(job, k + 1, c, ctx, data) for k, c in enumerate(raw.close_ups)]
    built.sort(key=lambda cf: cf[0]["atS"])
    pq = ctx.find_quote(raw.final.pull_quote, dur)
    pq_frame = int(min(nf - 1, round((pq.start_s if pq else 0.0) * fps)))
    frames = read_frames(ingest["original"], [f for _, f in built] + [pq_frame], fps)
    freeze_dir = job.path("freeze")
    freeze_dir.mkdir(exist_ok=True)
    for old in freeze_dir.glob("*.png"):
        old.unlink()
    closeups, debug_imgs, freeze_frames = [], [], []
    for n, (cu, f) in enumerate(built, start=1):
        cu["index"], cu["freezeImage"] = n, f"freeze/{n:02d}.png"
        rgb = frames[f]
        if cu["_visual"] == "open_hands":
            hands = hands_on(rgb, cu["_handsFace"], job.cfg.body.search_face_widths)
            if hands:
                lines = [h[list(chain)] for h in hands for chain in HAND_CHAINS]
                cu["overlay"] = {"kind": "handsSplit", "polylines": _pl(lines),
                                 "labels": [{"text": "PALM", "at": _pt(h[9])} for h in hands]}
                cu["caption"] = CAPTION["handsSplit"]
                pts = np.vstack(hands)  # the hands only: at zoom >= 3 the face and both hands rarely fit
                cu["cropBox"], cu["_zoom"] = crop_box(pts, W, H, job.cfg.closeups.crop_padding,
                                                      job.cfg.closeups.zoom_min, job.cfg.closeups.zoom_max)
        cv2.imwrite(str(freeze_dir / f"{n:02d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if job.debug:
            img = draw(rgb, cu)
            cv2.imwrite(str(job.debug_dir / f"s14_closeup_{n:02d}.png"), img)
            debug_imgs.append(img)
        freeze_frames.append({"index": n, "frame": f, "zoom": cu["_zoom"]})
        clean = {k: v for k, v in cu.items() if not k.startswith("_")}
        closeups.append(CloseUp.model_validate(clean).model_dump(by_alias=True, exclude_none=True))
    if job.debug and debug_imgs:
        w = max(i.shape[1] for i in debug_imgs)
        sheet = np.vstack([cv2.copyMakeBorder(i, 0, 8, 0, w - i.shape[1], cv2.BORDER_CONSTANT) for i in debug_imgs])
        cv2.imwrite(str(job.debug_dir / "s14_closeups.png"), sheet)

    # ---- event cards and the pull quote get their times from where the words are spoken
    first_guest = ctx.words[ctx.runs[0][0]]["startS"] if ctx.runs else 0.0
    events = []
    for c in raw.events:
        items = [ctx.by_id[i] for i in c.evidence_ids if i in ctx.by_id]
        near = items[0]["atS"] if items else (first_guest if c.category == "OPENING_WORDS" else dur)
        m = ctx.find_quote(c.anchor_quote, near)
        at = first_guest if c.category == "OPENING_WORDS" and m is None else (m.start_s if m else near)
        events.append(EventCard(category=c.category, at_s=round(at, 3), title=c.title, body=c.body,
                                evidence_ids=c.evidence_ids).model_dump(by_alias=True))
    events.sort(key=lambda e: e["atS"])
    pq_face = None
    if all(np.isfinite(ch[n][pq_frame]) for n in ("face_x", "face_y", "face_w", "face_h")):
        pq_face = tuple(round(float(ch[n][pq_frame]), 1) for n in ("face_x", "face_y", "face_w", "face_h"))
    if pq_frame in frames:
        cv2.imwrite(str(freeze_dir / "final.png"), cv2.cvtColor(frames[pq_frame], cv2.COLOR_RGB2BGR))
    final = FinalResult(stance_question=raw.final.stance_question, stance_answer=raw.final.stance_answer,
                        stance_summary=raw.final.stance_summary,
                        pull_quote={"text": raw.final.pull_quote, "at_s": round(pq.start_s if pq else 0.0, 3),
                                    "image": "freeze/final.png" if pq_frame in frames else None,
                                    "face_box": pq_face})
    job.write_json("closeups.json", {"closeUps": closeups, "events": events, "freezeFrames": freeze_frames,
                                     "final": final.model_dump(by_alias=True, exclude_none=True)})
    return {"closeUps": len(closeups), "events": len(events),
            "zoom": [ff["zoom"] for ff in freeze_frames], "overlays": [c["overlay"]["kind"] for c in closeups]}


STAGE = Stage(
    name="s14_closeups",
    run=run,
    outputs=["closeups.json"],
    config_keys=["profile", "closeups", "face.min_landmark_conf", "body.search_face_widths"],
    depends=["s01_ingest", "s07_guest", "s10_body", "s06_audio", "s13_validate", "s09_creases"],
    job_keys=["question", "pronoun", "reviews_digest"],
)

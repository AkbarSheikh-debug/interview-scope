"""s07_guest: face tracks -> identities -> the guest, shot kinds, and the guest's per-frame face channels.

Guest lock:
1. Track faces within each shot by box IoU.
2. Group tracks into identities (tracks that share a frame never merge): by colour-histogram similarity in the
   fast profile; in the full profile by SFace embedding cosine (s04_identity), with the histogram only for
   tracks too small to embed.
3. Mouth activity per identity. Fast: rolling std of the inner-lip gap in eye-distances (landmarks 13/14).
   Geometric, so two faces compare on one scale (the jawOpen blendshape read ~100x smaller on a bespectacled,
   low-res face in the real test clip and handed the interviewer's questions to the guest). Full: the
   active-speaker probability from Light-ASD (s05_asd), which reads sound and lips together.
4. Lock the guest:
   - with real diarization: the identity whose mouth activity correlates best with the guest speaker's turns;
   - without it (single-speaker fallback): audio-visual attribution. Each word goes to the visible face
     whose mouth moves most during it (or OFFSCREEN), decoded with Viterbi so a speaker change costs
     something unless there is a pause; the identity with most speech is the guest and the turns are
     rebuilt from those labels. This is what separates interviewer and guest without a token.
5. Shot kind: guest (guest face present), wide (guest plus another face of similar size), cutaway (no guest).
6. Guest channels from One-Euro-smoothed landmarks: face box, irises, lens tilt, mouth centre, head pose,
   brow and smile vs the guest's own median, a landmark confidence proxy (falls off in profile).
   Full profile adds action-unit intensities, mapped from MediaPipe's blendshapes (AU_BLENDSHAPES; no extra
   model).

Outputs: guest.json (speaker lock: turns, guest turns, word speakers, overlaps), face.json (tracks,
identities, shots with kinds), guest_landmarks.npy [F,478,2], face_channels.npz; debug: s07_guest.png
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from scope.filters import moving_mean, one_euro, rolling_std
from scope.job import Job, Stage

L_IRIS, R_IRIS = 468, 473  # 468 is the iris on the image's left for a frontal face (checked in tests)
# Eye-contour landmarks (16 per eye). Eye centre = contour centroid: steadier than the iris and independent of
# gaze; it is also where the glasses' lens centres sit.
LEFT_EYE = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
RIGHT_EYE = (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)
MOUTH_PTS = (61, 291, 0, 17)  # lip corners, upper-lip top, lower-lip bottom
INNER_LIP = (13, 14)  # inner upper / lower lip, centre


# --------------------------------------------------------------------------------------------
# Tracking and identity (pure, unit-tested)
# --------------------------------------------------------------------------------------------
def box_of(lm: np.ndarray) -> np.ndarray:
    return np.array([lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max()], np.float64)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def track_faces(frame: np.ndarray, boxes: np.ndarray, shots: list[dict], min_iou: float, max_gap: int) -> np.ndarray:
    """Track id per detection. Greedy IoU matching to the last box of live tracks; reset at shot cuts."""
    track = np.full(frame.size, -1, int)
    order = np.argsort(frame, kind="stable")
    shot_of = np.zeros(int(frame.max()) + 1 if frame.size else 1, int)
    for k, s in enumerate(shots):
        shot_of[s["startFrame"] : s["endFrame"]] = k
    live: dict[int, tuple[int, np.ndarray, int]] = {}  # track -> (last frame, last box, shot)
    next_id = 0
    i = 0
    while i < order.size:
        f = frame[order[i]]
        j = i
        while j < order.size and frame[order[j]] == f:
            j += 1
        dets = order[i:j]
        cands = []
        for d in dets:
            for t, (lf, lb, sh) in live.items():
                if sh == shot_of[f] and f - lf <= max_gap + 1:
                    v = iou(boxes[d], lb)
                    if v >= min_iou:
                        cands.append((v, d, t))
        used_d, used_t = set(), set()
        for _v, d, t in sorted(cands, reverse=True):
            if d in used_d or t in used_t:
                continue
            track[d] = t
            used_d.add(d)
            used_t.add(t)
        for d in dets:
            if track[d] < 0:
                track[d] = next_id
                next_id += 1
            live[track[d]] = (f, boxes[d], shot_of[f])
        i = j
    return track


def hist_corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def group_identities(track: np.ndarray, frame: np.ndarray, hist: np.ndarray, min_sim: float,
                     emb: dict[int, np.ndarray] | None = None, emb_min: float = 0.363) -> dict[int, int]:
    """track -> identity. Longest tracks first; merge into an identity if similar and never on screen together.

    With `emb` (full profile: unit face embeddings per track), a track and an identity that both have embeddings
    are compared by cosine (>= emb_min); otherwise by colour-histogram correlation (>= min_sim)."""
    emb = emb or {}
    tracks = np.unique(track)
    frames_of = {t: set(frame[track == t].tolist()) for t in tracks}
    mean_hist = {t: hist[track == t].mean(axis=0) for t in tracks}
    ident: dict[int, int] = {}
    groups: list[dict] = []  # {"hist": sum hist, "n": count, "emb": sum emb or None, "frames": set}
    for t in sorted(tracks, key=lambda t: -len(frames_of[t])):
        e = emb.get(int(t))
        best, best_score = None, -np.inf
        for g_id, g in enumerate(groups):
            if g["frames"] & frames_of[t]:
                continue
            if e is not None and g["emb"] is not None:
                ge = g["emb"] / (np.linalg.norm(g["emb"]) + 1e-12)
                sim, thr = float(ge @ e), emb_min
            else:
                sim, thr = hist_corr(g["hist"] / g["n"], mean_hist[t]), min_sim
            if sim >= thr and sim - thr > best_score:
                best, best_score = g_id, sim - thr
        if best is None:
            groups.append({"hist": mean_hist[t].copy(), "n": 1, "frames": set(frames_of[t]),
                           "emb": None if e is None else e.copy()})
            best = len(groups) - 1
        else:
            g = groups[best]
            g["hist"] += mean_hist[t]
            g["n"] += 1
            g["frames"] |= frames_of[t]
            if e is not None:
                g["emb"] = e.copy() if g["emb"] is None else g["emb"] + e
        ident[int(t)] = best
    return ident


# Action units from MediaPipe blendshapes (full profile). Proxies, not a FACS coder: each AU reads the blendshape
# that moves the same muscles, as a 0..1 intensity (mean of the left and right shapes where there are two).
AU_BLENDSHAPES: dict[str, tuple[str, ...]] = {
    "au1": ("browInnerUp",),
    "au2": ("browOuterUpLeft", "browOuterUpRight"),
    "au4": ("browDownLeft", "browDownRight"),
    "au6": ("cheekSquintLeft", "cheekSquintRight"),
    "au12": ("mouthSmileLeft", "mouthSmileRight"),
    "au15": ("mouthFrownLeft", "mouthFrownRight"),
    "au17": ("mouthShrugLower",),
    "au24": ("mouthPressLeft", "mouthPressRight"),
    "au26": ("jawOpen",),
}


def au_channels(gbs: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    return {au: np.mean([gbs[:, names.index(n)] for n in shapes], axis=0).astype(np.float32)
            for au, shapes in AU_BLENDSHAPES.items()}


def asd_activity(score: np.ndarray, det_at: np.ndarray, half: int) -> np.ndarray:
    """Per-frame speaking probability of one identity from Light-ASD logits (NaN where not scored)."""
    from scope.filters import moving_mean

    logit = np.where(det_at >= 0, score[np.clip(det_at, 0, None)], np.nan)
    return 1.0 / (1.0 + np.exp(-moving_mean(logit, half)))


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 10:
        return float("nan")
    x, y = x[ok], y[ok]
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def lip_gap_iod(lm: np.ndarray) -> np.ndarray:
    """Inner-lip gap in eye-distances for landmarks [N, 478, 2+]."""
    gap = np.linalg.norm(lm[:, INNER_LIP[0], :2] - lm[:, INNER_LIP[1], :2], axis=1)
    iod = np.linalg.norm(lm[:, list(LEFT_EYE), :2].mean(1) - lm[:, list(RIGHT_EYE), :2].mean(1), axis=1)
    return gap / np.maximum(iod, 1e-6)


def attribute_words(words: list[dict], activity: dict[int, np.ndarray], fps: float, still_pct: float = 30,
                    switch_cost: float = 1.5, free_switch_gap_s: float = 1.0, full_weight_s: float = 0.25,
                    max_word_window_s: float = 0.6, dropout_frames: int = 5) -> list[int | str]:
    """Audio-visual speaker per word: the visible identity whose mouth moves most, or OFFSCREEN when every
    visible face is still. Viterbi over the words.

    Score of a face for a word = w * log(activity / still), with w = min(1, duration / full_weight_s): a
    40 ms word is weak evidence. Only the first max_word_window_s of a word counts (the aligner sometimes
    stretches a word across the following pause). A face missing for most of the word but seen within
    dropout_frames of it (a detector dropout) scores 0, "no evidence"; a face not there at all cannot speak.
    Changing speaker costs switch_cost, falling linearly to 0 across a pause of free_switch_gap_s."""
    if not words:
        return []
    all_vals = np.concatenate([a[~np.isnan(a)] for a in activity.values()]) if activity else np.array([])
    still = max(float(np.percentile(all_vals, still_pct)) if all_vals.size else 0.0, 1e-9)
    states: list[int | str] = [*activity.keys(), "OFFSCREEN"]
    emit = np.full((len(words), len(states)), -np.inf)
    for k, w in enumerate(words):
        end = min(w["endS"], w["startS"] + max_word_window_s)
        a, b = int(math.floor(w["startS"] * fps)), int(math.ceil(end * fps)) + 1
        weight = min(1.0, max(end - w["startS"], 0.0) / full_weight_s) if full_weight_s > 0 else 1.0
        for j, act in enumerate(activity.values()):
            seg = act[max(a, 0) : min(b, act.size)]
            if seg.size and np.mean(~np.isnan(seg)) >= 0.5:
                emit[k, j] = weight * math.log(max(float(np.nanmean(seg)), still * 1e-3) / still)
            elif np.any(~np.isnan(act[max(a - dropout_frames, 0) : min(b + dropout_frames, act.size)])):
                emit[k, j] = 0.0
        emit[k, -1] = 1e-9  # a face exactly at the still level is still
    score = emit[0].copy()
    back = np.zeros((len(words), len(states)), int)
    for k in range(1, len(words)):
        gap = words[k]["startS"] - words[k - 1]["endS"]
        cost = switch_cost * max(0.0, 1.0 - gap / free_switch_gap_s) if free_switch_gap_s > 0 else 0.0
        trans = score[:, None] - cost * (1 - np.eye(len(states)))  # [from, to]
        back[k] = np.argmax(trans, axis=0)
        score = trans[back[k], np.arange(len(states))] + emit[k]
    path = [int(np.argmax(score))]
    for k in range(len(words) - 1, 0, -1):
        path.append(int(back[k, path[-1]]))
    return [states[j] for j in reversed(path)]


def turns_from_labels(words: list[dict], labels: list[str], max_gap: float) -> list[dict]:
    turns: list[dict] = []
    for w, lab in zip(words, labels, strict=True):
        if turns and turns[-1]["speakerId"] == lab and w["startS"] - turns[-1]["endS"] <= max_gap:
            turns[-1]["endS"] = w["endS"]
        else:
            turns.append({"speakerId": lab, "startS": w["startS"], "endS": w["endS"]})
    return turns


def head_angles(mat: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees from MediaPipe's facial transformation matrix.
    Roll sign is flipped so + = clockwise on screen, matching lens tilt (checked in tests)."""
    r = mat[:3, :3]
    yaw = math.degrees(math.asin(max(-1.0, min(1.0, float(r[0, 2])))))
    pitch = math.degrees(math.atan2(-float(r[1, 2]), float(r[2, 2])))
    roll = -math.degrees(math.atan2(float(r[1, 0]), float(r[0, 0])))
    return yaw, pitch, roll


# --------------------------------------------------------------------------------------------
# Stage
# --------------------------------------------------------------------------------------------
def run(job: Job) -> dict:
    fc = job.cfg.face
    ingest = job.read_json("ingest.json")
    fps, nf = ingest["fps"], ingest["numFrames"]
    raw = job.read_npz("faces_raw.npz")
    shots = job.read_json("shots_raw.json")["shots"]
    cuts = job.read_json("shots_raw.json")["cuts"]
    dia = job.read_json("diarization.json")
    words = job.read_json("transcript.json")["words"]
    bs_names = [str(x) for x in raw["bs_names"]]
    frame, lm, bs, mat, hist = raw["frame"], raw["lm"], raw["bs"], raw["mat"], raw["hist"]
    if frame.size == 0:
        raise RuntimeError("no faces found in the clip")

    boxes = np.stack([box_of(x) for x in lm])
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    track = track_faces(frame, boxes, shots, fc.track_iou, fc.max_gap_frames)
    full = job.cfg.profile == "full"
    emb = None
    if full:
        idn = job.read_npz("identity.npz")
        if not np.array_equal(idn["track"], track):
            raise RuntimeError("s04_identity tracks differ from s07_guest's; rerun with --force s04_identity")
        emb = {int(t): e.astype(np.float64) for t, e in zip(idn["track_ids"], idn["emb"], strict=True)}
    ident_of_track = group_identities(track, frame, hist, fc.appearance_min, emb, fc.identity.min_cosine)
    ident = np.array([ident_of_track[int(t)] for t in track])
    idents = sorted(set(ident.tolist()))

    # per identity, per frame: detection index (largest face if two), mouth activity
    det_at = {i: np.full(nf, -1, int) for i in idents}
    for d in np.argsort(area):  # ascending, so the largest wins
        det_at[int(ident[d])][int(frame[d])] = d
    lip = lip_gap_iod(lm)
    half = max(1, int(round(fc.mouth_activity_window_s / 2 * fps)))
    activity = {}
    for i in idents:
        series = np.where(det_at[i] >= 0, lip[np.clip(det_at[i], 0, None)], np.nan)
        activity[i] = rolling_std(series, half)
    if full:  # Light-ASD speaking probability replaces lip-gap activity
        score = job.read_npz("asd.npz")["score"]
        half_asd = max(1, int(round(fc.asd.smooth_s / 2 * fps)))
        activity = {i: asd_activity(score, det_at[i], half_asd) for i in idents}
    act_name = "asd" if full else "mouth"

    # ---- guest lock ---------------------------------------------------------------------
    t_frames = np.arange(nf) / fps
    if dia["backend"] != "single_speaker_fallback":
        method = f"diarization+{act_name}"
        g_spk = dia["guestSpeakerId"]
        speaking = np.zeros(nf)
        for t in dia["turns"]:
            if t["speakerId"] == g_spk:
                speaking[(t_frames >= t["startS"]) & (t_frames < t["endS"])] = 1
        corr = {i: pearson(activity[i], speaking) for i in idents}
        valid = {i: c for i, c in corr.items() if not math.isnan(c)}
        if valid and max(valid.values()) >= fc.speak_corr_min:
            guest_ident = max(valid, key=lambda k: valid[k])
        else:
            guest_ident = max(idents, key=lambda i: float(np.median(area[ident == i])) * (ident == i).sum())
            method += " (weak: largest face)"
        guest_info = {
            "method": method, "guestSpeakerId": g_spk, "turns": dia["turns"], "overlaps": dia["overlaps"],
            "wordSpeakers": dia["wordSpeakers"], "speakerTotals": dia["speakerTotals"],
            "identityCorrelation": {str(k): None if math.isnan(v) else round(v, 3) for k, v in corr.items()},
        }
    else:
        method = "audio-visual (no diarization)" + (", active speaker model" if full else "")
        at = fc.attribution
        labels_raw = attribute_words(words, activity, fps, at.still_pct, at.switch_cost, at.free_switch_gap_s,
                                     at.full_weight_s, at.max_word_window_s, fc.max_gap_frames)
        labels = [lab if lab == "OFFSCREEN" else f"FACE_{lab}" for lab in labels_raw]
        totals: dict[str, float] = {}
        for w, lab in zip(words, labels, strict=True):
            totals[lab] = totals.get(lab, 0.0) + (w["endS"] - w["startS"])
        faces_only = {k: v for k, v in totals.items() if k != "OFFSCREEN"}
        if not faces_only:
            raise RuntimeError("no visible face moved its mouth during speech; pass --guest")
        g_spk = job.guest or max(faces_only, key=lambda k: faces_only[k])
        guest_ident = int(g_spk.split("_")[1]) if g_spk.startswith("FACE_") else idents[0]
        turns = turns_from_labels(words, labels, job.cfg.diarization.fallback_gap_s)
        guest_info = {
            "method": method, "guestSpeakerId": g_spk, "turns": turns, "overlaps": [],
            "wordSpeakers": labels, "speakerTotals": {k: round(v, 2) for k, v in sorted(totals.items())},
        }
    guest_info["guestIdentity"] = int(guest_ident)
    guest_info["guestTurns"] = [t for t in guest_info["turns"] if t["speakerId"] == guest_info["guestSpeakerId"]]
    job.write_json("guest.json", guest_info)

    # ---- shot kinds -----------------------------------------------------------------------
    g_det = det_at[guest_ident]
    shot_out = []
    for s in shots:
        a, b = s["startFrame"], s["endFrame"]
        cover = float(np.mean(g_det[a:b] >= 0))
        kind = "cutaway"
        if cover >= fc.min_shot_coverage:
            kind = "guest"
            g_area = float(np.median(area[g_det[a:b][g_det[a:b] >= 0]]))
            for i in idents:
                if i == guest_ident:
                    continue
                o = det_at[i][a:b]
                present = np.mean(o >= 0) >= fc.min_shot_coverage
                if present and np.median(area[o[o >= 0]]) >= fc.wide_area_ratio * g_area:
                    kind = "wide"
        shot_out.append({**s, "startS": round(a / fps, 3), "endS": round(b / fps, 3), "kind": kind,
                         "guestCoverage": round(cover, 3)})

    # ---- guest channels -------------------------------------------------------------------
    has = g_det >= 0
    glm = np.full((nf, 478, 2), np.nan, np.float32)
    glm[has] = lm[g_det[has]]
    oe = fc.one_euro
    glm = one_euro(glm, fps, oe.min_cutoff, oe.beta, oe.d_cutoff, cuts).astype(np.float32)
    np.save(job.path("guest_landmarks.npy"), glm)

    ang = np.full((nf, 3), np.nan)
    for f in np.flatnonzero(has):
        ang[f] = head_angles(mat[g_det[f]])
    ang = one_euro(ang, fps, oe.min_cutoff, oe.beta * 0.2, oe.d_cutoff, cuts)
    gbs = np.full((nf, bs.shape[1]), np.nan, np.float32)
    gbs[has] = bs[g_det[has]]

    eye_l, eye_r = glm[:, list(LEFT_EYE)].mean(axis=1), glm[:, list(RIGHT_EYE)].mean(axis=1)
    mouth = glm[:, list(MOUTH_PTS)].mean(axis=1)
    with warnings.catch_warnings():  # frames without the guest are all-NaN rows: NaN is the right answer
        warnings.simplefilter("ignore", RuntimeWarning)
        x0, y0 = np.nanmin(glm[:, :, 0], axis=1), np.nanmin(glm[:, :, 1], axis=1)
        x1, y1 = np.nanmax(glm[:, :, 0], axis=1), np.nanmax(glm[:, :, 1], axis=1)
    iod = np.hypot(*(eye_r - eye_l).T)
    tilt = np.degrees(np.arctan2(eye_r[:, 1] - eye_l[:, 1], eye_r[:, 0] - eye_l[:, 0]))

    def b(name: str) -> np.ndarray:
        return gbs[:, bs_names.index(name)].astype(np.float64)

    brow_raw = b("browInnerUp") + (b("browOuterUpLeft") + b("browOuterUpRight")) / 2
    smile_raw = (b("mouthSmileLeft") + b("mouthSmileRight")) / 2
    med_b = float(np.nanmedian(brow_raw))
    # SD, not MAD: brow scores are bimodal (relaxed ~0.04, raised 0.3-1.3 in the VOA clip), and a MAD of the
    # relaxed mode made ordinary raises read 30+ "SD". The plan's rule is SDs of the guest's own baseline.
    sd_b = float(np.nanstd(brow_raw)) + 1e-6
    med_s = float(np.nanmedian(smile_raw))
    yaw = ang[:, 0]
    y_lo, y_hi = fc.profile_yaw_deg
    conf = np.clip(1 - (np.abs(yaw) - y_lo) / (y_hi - y_lo), 0, 1)
    conf[~has] = np.nan
    half_disp = max(1, int(round(job.cfg.display.smooth_window_s / 2 * fps)))

    channels = {
        "face_x": x0, "face_y": y0, "face_w": x1 - x0, "face_h": y1 - y0, "iod_px": iod,
        "eye_l_x": eye_l[:, 0], "eye_l_y": eye_l[:, 1], "eye_r_x": eye_r[:, 0], "eye_r_y": eye_r[:, 1],
        "mouth_cx": mouth[:, 0], "mouth_cy": mouth[:, 1],
        "head_yaw_deg": ang[:, 0], "head_pitch_deg": ang[:, 1], "head_roll_deg": ang[:, 2],
        "lens_tilt_deg": tilt,
        "brow_raise": (brow_raw - med_b) / sd_b,
        "smile": np.clip(smile_raw - med_s, 0, 1),
        "landmark_conf": conf,
        "disp_tilt_deg": moving_mean(tilt, half_disp, cuts),
    }
    if full:
        channels.update(au_channels(gbs, bs_names))
    np.savez(job.path("face_channels.npz"), **{k: np.asarray(v, np.float32) for k, v in channels.items()},
             blendshapes=gbs, blendshape_names=np.asarray(bs_names))

    face = {
        "numFrames": nf,
        "identities": [{"id": int(i), "frames": int((det_at[i] >= 0).sum()),
                        "medianArea": round(float(np.median(area[ident == i])), 1),
                        "tracks": sorted({int(t) for t in track[ident == i]})} for i in idents],
        "guestIdentity": int(guest_ident),
        "guestFrames": int(has.sum()),
        "shots": shot_out,
        "baselines": {"browRaw": round(med_b, 4), "browSd": round(sd_b, 4), "smileRaw": round(med_s, 4)},
        "method": guest_info["method"],
    }
    job.write_json("face.json", face)
    if job.debug:
        from scope.stages.s07_debug import plot_guest

        plot_guest(job, face, guest_info, activity, words)
    return {"identities": len(idents), "guestIdentity": int(guest_ident), "guestSpeaker": guest_info["guestSpeakerId"],
            "method": guest_info["method"], "guestFrames": int(has.sum()),
            "shotKinds": {k: sum(s["kind"] == k for s in shot_out) for k in ("guest", "wide", "cutaway")}}


STAGE = Stage(
    name="s07_guest",
    run=run,
    outputs=["guest.json", "face.json", "guest_landmarks.npy", "face_channels.npz"],
    config_keys=["profile", "face", "display", "diarization"],
    depends=["s01_ingest", "s03_transcript", "s04_shots", "s05_diarize", "s07_face", "s04_identity", "s05_asd"],
    job_keys=["guest"],
    version=5,  # 2: eye contours; 3: lip-gap activity + Viterbi attribution; 4: brow z uses SD; 5: full profile
)

"""s08 motion: optical flow inside the guest's mouth box, plus the vision debug MP4.

mouth_flow_px_fr: Farneback flow magnitude in the mouth box between consecutive frames, in working-copy px per
frame (the reel's "Mouth 1.3 px/fr"). It includes head motion.
mouth_flow_iod_s: the same in eye-distances per second, comparable across clips and resolutions.
mouth_flow_stab_px_fr (full profile): head-stabilised (`stabilised_flow`). Dense flow over the face (Farneback as in
the fast profile; DIS or RAFT with `motion.stab_flow`), minus the head's own motion: an affine field fitted to the
flow of the upper face (above the nose tip, eyes masked out). Large head motions are aligned first by warping the
previous frame with that field and repeating. Everything runs on the working copy's pixels at source scale (no
upscaled canonical frame). A nod or head turn alone reads near 0 (synthetic test: < 0.2 px/fr).
No flow across a cut or where the guest is not visible (NaN).

Outputs: motion.npz; debug: s08_vision.mp4 (landmarks, face brackets, lens line + angle, mouth box + px/fr,
other faces, shot kind, current word and speaker on every frame)
"""

from __future__ import annotations

from contextlib import ExitStack

import cv2
import numpy as np

from scope.filters import moving_mean
from scope.job import Job, Stage
from scope.video import DebugVideo, frames

TEAL = (190, 200, 90)  # BGR
LIME = (82, 217, 169)
ORANGE = (110, 141, 214)
GREY = (150, 150, 150)


def mouth_box(cx: float, cy: float, iod: float, size_iod: tuple[float, float], w: int, h: int):
    bw, bh = size_iod[0] * iod, size_iod[1] * iod
    x0, y0 = int(round(cx - bw / 2)), int(round(cy - bh / 2))
    x1, y1 = int(round(cx + bw / 2)), int(round(cy + bh / 2))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return (x0, y0, x1, y1) if x1 - x0 >= 8 and y1 - y0 >= 8 else None


FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
             149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
NOSE_TIP = (4, 5)
MOUTH_CENTRE = (61, 291, 0, 17)


def _dis():
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def farneback_fn(fb):
    def f(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return cv2.calcOpticalFlowFarneback(a, b, None, fb.pyr_scale, fb.levels, fb.winsize, fb.iterations,
                                            fb.poly_n, fb.poly_sigma, 0)
    return f


def upper_face_mask(lm: np.ndarray, iod: float, x0: int, y0: int, shape: tuple[int, int]) -> np.ndarray:
    """Pixels that move with the skull: inside the face oval, above the nose tip, outside both eyes (blinks)."""
    from scope.stages.s07_guest import LEFT_EYE, RIGHT_EYE

    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull((lm[list(FACE_OVAL)] - [x0, y0]).astype(np.int32)), 1)
    mask[max(0, int(lm[list(NOSE_TIP)].mean(0)[1] - y0)) :] = 0
    for eye in (LEFT_EYE, RIGHT_EYE):
        q = lm[list(eye)] - [x0, y0]
        ex0, ey0 = (q.min(0) - 0.12 * iod).astype(int)
        ex1, ey1 = (q.max(0) + 0.12 * iod).astype(int)
        mask[max(0, ey0) : max(0, ey1), max(0, ex0) : max(0, ex1)] = 0
    return cv2.erode(mask, np.ones((5, 5), np.uint8))


def fit_affine_flow(flow: np.ndarray, mask: np.ndarray, max_points: int = 4000) -> tuple[np.ndarray, np.ndarray] | None:
    """Least-squares affine motion field (u = cx . [x, y, 1], v = cy . [x, y, 1]) of the masked flow, refitted once
    without points far off the first fit (a brow raise or a hand in front of the forehead)."""
    ys, xs = np.nonzero(mask)
    if xs.size < 50:
        return None
    step = max(1, xs.size // max_points)
    ys, xs = ys[::step], xs[::step]
    a = np.stack([xs, ys, np.ones(xs.size)], 1).astype(np.float64)
    u, v = flow[ys, xs, 0].astype(np.float64), flow[ys, xs, 1].astype(np.float64)
    keep = np.ones(xs.size, bool)
    for _ in range(2):
        cx = np.linalg.lstsq(a[keep], u[keep], rcond=None)[0]
        cy = np.linalg.lstsq(a[keep], v[keep], rcond=None)[0]
        r = np.hypot(a @ cx - u, a @ cy - v)
        keep = r <= max(2.5 * float(np.median(r)), 0.05)
    return cx, cy


def stabilised_flow(prev: np.ndarray, cur: np.ndarray, lm: np.ndarray, iod: float, mouth_iod: tuple[float, float],
                    flow_fn, prealign_px: float) -> float:
    """Mean non-rigid flow (px/frame) in the mouth box: dense flow over the face minus the head's own motion.

    The head's motion is an affine field fitted to the flow of the upper face (upper_face_mask). When it moves any
    face pixel more than prealign_px, the previous frame is first warped by that field (Lanczos) and the flow and
    fit are redone on the aligned pair, because a single flow pass under-reads large motions. A still head is never
    warped, so interpolation never adds blur that would read as motion. lm: the current frame's landmarks."""
    if not np.isfinite(lm).all() or not np.isfinite(iod) or iod <= 0:
        return float("nan")
    h, w = cur.shape
    pad = 0.25 * iod
    x0, y0 = (int(max(0, v - pad)) for v in lm.min(0))
    x1, y1 = (int(min(lim, v + pad)) for v, lim in zip(lm.max(0), (w, h), strict=True))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return float("nan")
    a_img, b_img = np.ascontiguousarray(prev[y0:y1, x0:x1]), np.ascontiguousarray(cur[y0:y1, x0:x1])
    mask = upper_face_mask(lm, iod, x0, y0, b_img.shape)
    flow = flow_fn(a_img, b_img)
    fit = fit_affine_flow(flow, mask)
    if fit is None:
        return float("nan")
    cx, cy = fit
    gy, gx = np.mgrid[0 : y1 - y0 : 8, 0 : x1 - x0 : 8]
    grid = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], 1)
    if float(np.max(np.hypot(grid @ cx, grid @ cy))) > prealign_px:
        m = np.array([[1 + cx[0], cx[1], cx[2]], [cy[0], 1 + cy[1], cy[2]]])  # prev px -> cur px
        a_img = cv2.warpAffine(a_img, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LANCZOS4,
                               borderMode=cv2.BORDER_REPLICATE)
        flow = flow_fn(a_img, b_img)
        fit = fit_affine_flow(flow, mask)
        if fit is None:
            return float("nan")
        cx, cy = fit
    mc = lm[list(MOUTH_CENTRE)].mean(0) - [x0, y0]
    bw, bh = mouth_iod[0] * iod, mouth_iod[1] * iod
    bx0, by0 = max(0, int(round(mc[0] - bw / 2))), max(0, int(round(mc[1] - bh / 2)))
    bx1, by1 = min(x1 - x0, int(round(mc[0] + bw / 2))), min(y1 - y0, int(round(mc[1] + bh / 2)))
    if bx1 - bx0 < 4 or by1 - by0 < 4:
        return float("nan")
    my, mx = np.mgrid[by0:by1, bx0:bx1]
    pts = np.stack([mx.ravel(), my.ravel(), np.ones(mx.size)], 1)
    f = flow[by0:by1, bx0:bx1].reshape(-1, 2)
    du, dv = f[:, 0] - pts @ cx, f[:, 1] - pts @ cy
    return float(np.mean(np.hypot(du, dv)))


class RaftFlow:
    """torchvision RAFT-small (weights C_T_V2), optional (`motion.stab_flow: raft`; see MODELS.md licence note)."""

    def __init__(self, device: str):
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        self.device = device
        self.net = raft_small(weights=Raft_Small_Weights.C_T_V2).to(device).eval()

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        import torch

        h, w = a.shape
        ph, pw = (-h) % 8, (-w) % 8

        def t(x):
            x = np.pad(x, ((0, ph), (0, pw)), mode="edge").astype(np.float32) / 127.5 - 1
            return torch.from_numpy(np.repeat(x[None, None], 3, 1)).to(self.device)

        with torch.no_grad():
            f = self.net(t(a), t(b), num_flow_updates=12)[-1][0].permute(1, 2, 0).cpu().numpy()
        return f[:h, :w]


def flow_magnitude(prev: np.ndarray, cur: np.ndarray, box, fb) -> float:
    x0, y0, x1, y1 = box
    flow = cv2.calcOpticalFlowFarneback(prev[y0:y1, x0:x1], cur[y0:y1, x0:x1], None, fb.pyr_scale, fb.levels,
                                        fb.winsize, fb.iterations, fb.poly_n, fb.poly_sigma, 0)
    return float(np.mean(np.hypot(flow[..., 0], flow[..., 1])))


def _brackets(img, x0, y0, x1, y1, color, k=0.18, t=2):
    lx, ly = int((x1 - x0) * k), int((y1 - y0) * k)
    for (ax, ay, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (ax, ay), (ax + dx * lx, ay), color, t, cv2.LINE_AA)
        cv2.line(img, (ax, ay), (ax, ay + dy * ly), color, t, cv2.LINE_AA)


def _text(img, s, org, color=(240, 240, 240), scale=0.55):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def run(job: Job) -> dict:
    ingest = job.read_json("ingest.json")
    fps, nf, W, H = ingest["fps"], ingest["numFrames"], ingest["width"], ingest["height"]
    ch = job.read_npz("face_channels.npz")
    glm = np.load(job.path("guest_landmarks.npy"))
    raw = job.read_npz("faces_raw.npz")
    face, guest = job.read_json("face.json"), job.read_json("guest.json")
    words = job.read_json("transcript.json")["words"]
    cuts = set(job.read_json("shots_raw.json")["cuts"])
    mc = job.cfg.motion
    cx, cy, iod = ch["mouth_cx"], ch["mouth_cy"], ch["iod_px"]

    flow = np.full(nf, np.nan)
    full = job.cfg.profile == "full"
    stab = np.full(nf, np.nan)
    flow_fn = None
    gpu = ExitStack()  # holds the RAFT gpu_stage open for the frame loop
    if full:
        if mc.stab_flow == "raft":
            import torch

            from scope.vram import gpu_stage

            gpu.enter_context(gpu_stage("s08_raft", job.cfg.gpu.stage_max_gb.get("s08_raft",
                                                                                 job.cfg.gpu.default_max_gb)))
            flow_fn = RaftFlow("cuda" if torch.cuda.is_available() else "cpu")
        elif mc.stab_flow == "dis":
            dis = _dis()

            def flow_fn(a, b):
                return dis.calc(a, b, None)
        else:
            flow_fn = farneback_fn(mc.farneback)
    dbg = DebugVideo(job.debug_dir / "s08_vision.mp4", fps, W, H, job.cfg.debug.video_width,
                     job.cfg.debug.video_crf) if job.debug else None
    shot_kind = np.empty(nf, object)
    for s in face["shots"]:
        shot_kind[s["startFrame"] : s["endFrame"]] = s["kind"]
    word_at = np.full(nf, -1, int)
    for k, w in enumerate(words):
        word_at[int(w["startS"] * fps) : int(np.ceil(w["endS"] * fps)) + 1] = k
    det_by_frame: dict[int, list[int]] = {}
    for d, f in enumerate(raw["frame"]):
        det_by_frame.setdefault(int(f), []).append(d)

    prev_gray = None
    for i, bgr in frames(job.path("working.mp4"), "bgr24"):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        box = None
        if not np.isnan(cx[i]) and not np.isnan(iod[i]):
            box = mouth_box(float(cx[i]), float(cy[i]), float(iod[i]), mc.mouth_box_iod, W, H)
            if box and prev_gray is not None and i not in cuts and not np.isnan(cx[i - 1]):
                flow[i] = flow_magnitude(prev_gray, gray, box, mc.farneback)
                if full:
                    stab[i] = stabilised_flow(prev_gray, gray, glm[i], float(iod[i]), mc.mouth_box_iod, flow_fn,
                                              mc.stab_prealign_px)
        prev_gray = gray
        if dbg is None:
            continue
        img = dbg.resize(bgr)
        s = dbg.scale
        for d in det_by_frame.get(i, []):  # every face MediaPipe saw, thin grey box
            p = raw["lm"][d]
            cv2.rectangle(img, tuple((p.min(0) * s).astype(int)), tuple((p.max(0) * s).astype(int)), GREY, 1)
        if not np.isnan(ch["face_x"][i]):
            pts = (glm[i] * s).astype(int)
            for x, y in pts[::2]:
                img[max(0, min(y, img.shape[0] - 1)), max(0, min(x, img.shape[1] - 1))] = TEAL
            fx, fy = ch["face_x"][i] * s, ch["face_y"][i] * s
            _brackets(img, int(fx), int(fy), int(fx + ch["face_w"][i] * s), int(fy + ch["face_h"][i] * s), LIME)
            el = (int(ch["eye_l_x"][i] * s), int(ch["eye_l_y"][i] * s))
            er = (int(ch["eye_r_x"][i] * s), int(ch["eye_r_y"][i] * s))
            cv2.line(img, el, er, TEAL, 2, cv2.LINE_AA)
            for e in (el, er):
                cv2.circle(img, e, 3, TEAL, -1, cv2.LINE_AA)
            _text(img, f"{ch['disp_tilt_deg'][i]:+.1f} deg", (er[0] + 10, er[1] - 6), LIME)
            if box:
                x0, y0, x1, y1 = (int(v * s) for v in box)
                cv2.rectangle(img, (x0, y0), (x1, y1), ORANGE, 1, cv2.LINE_AA)
                val = "..." if np.isnan(flow[i]) else f"{flow[i]:.1f}"
                _text(img, f"MOUTH {val} px/fr", (x0, y1 + 16), ORANGE)
                if full:
                    sv = "..." if np.isnan(stab[i]) else f"{stab[i]:.1f}"
                    _text(img, f"STAB {sv} px/fr", (x0, y1 + 36), ORANGE)
        k = word_at[i]
        spk = guest["wordSpeakers"][k] if k >= 0 else None
        who = "" if spk is None else (" GUEST" if spk == guest["guestSpeakerId"] else f" {spk}")
        _text(img, f"{i / fps:7.2f}s  f{i}  {shot_kind[i]}  conf {ch['landmark_conf'][i]:.2f}", (10, 22))
        if k >= 0:
            _text(img, f"{words[k]['text']}{who}", (10, 46), LIME if who == " GUEST" else (240, 240, 240))
        dbg.write(img)
    if dbg:
        dbg.close()
    flow_fn = None
    gpu.close()

    half = max(1, int(round(job.cfg.display.smooth_window_s / 2 * fps)))
    cut_list = sorted(cuts)
    extra = {"mouth_flow_stab_px_fr": stab.astype(np.float32)} if full else {}
    np.savez(job.path("motion.npz"), **extra,
             mouth_flow_px_fr=flow.astype(np.float32),
             mouth_flow_iod_s=(flow * fps / iod).astype(np.float32),
             disp_mouth_px_fr=moving_mean(flow, half, cut_list).astype(np.float32))
    v = flow[~np.isnan(flow)]
    out = {"framesWithFlow": int(v.size), "medianPxFr": round(float(np.median(v)), 3) if v.size else None,
           "p95PxFr": round(float(np.percentile(v, 95)), 3) if v.size else None}
    sv = stab[~np.isnan(stab)]
    if full and sv.size:
        out.update(stabMedianPxFr=round(float(np.median(sv)), 3), stabP95PxFr=round(float(np.percentile(sv, 95)), 3))
    return out


STAGE = Stage(
    name="s08_motion",
    run=run,
    outputs=["motion.npz"],
    config_keys=["profile", "motion", "display", "debug", "gpu"],
    depends=["s01_ingest", "s03_transcript", "s04_shots", "s07_face", "s07_guest"],
)

"""s09 creases and glasses (full profile).

Forehead creases: on frames where brow_raise >= `creases.scan_brow_sd`, the forehead (between the brow line and
MediaPipe's top-of-forehead point, `width_iod` eye-distances wide) is resampled upright at source scale (no
upscaling) and a Hessian ridge filter at sigma = `ridge_sigma_iod` x iod marks dark, near-horizontal lines
(valleys: largest curvature across the line, at most `max_angle_deg` from horizontal). Connected lines at least
`min_length_iod` long and above `min_strength` (scale-normalised curvature, grey levels) get a smooth quadratic
fitted; the strongest `max_curves` are kept, mapped back to frame pixels. s14 draws these on brow close-ups and
falls back to the brow-offset curves (fast profile) when fewer than two are found.

Glasses rim: in an upright eye-region patch, a thin horizontal line (dark or bright) crossing the nose bridge is
the frame's bridge; when its response beats `glasses.bridge_min`, thin-line points within `rim_band_iod` of
that height over both lenses get a robust line fit, and its angle (frame coordinates, + = clockwise like lens
tilt) is glasses_rim_tilt_deg. The two-lens baseline is about twice the eye-centre distance, so the angle is
steadier. NaN without glasses (and for the whole clip when glasses are found in less than `min_share` of the
guest's frames).

Outputs: creases.json {frames: {frame: [[x, y], ...] per curve}, ...}, glasses.npz {glasses_rim_tilt_deg};
debug: s09_creases.mp4 (each scanned frame: forehead crop with the ridge curves in lime, the fallback curves in
grey) and s09_glasses.png
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from scope.job import Job, Stage
from scope.video import DebugVideo, frames

BROW_L = (70, 63, 105, 66, 107)  # upper brow contour, image-left brow
BROW_R = (300, 293, 334, 296, 336)
FOREHEAD_TOP = 10
BRIDGE = 168


def upright_frame(origin: np.ndarray, eye_l: np.ndarray, eye_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors (along the eye line, image-left to right; 'up' on the face)."""
    ex = (eye_r - eye_l) / (np.linalg.norm(eye_r - eye_l) + 1e-9)
    up = np.array([ex[1], -ex[0]])  # ex rotated 90 degrees counterclockwise on screen (y down)
    return ex, up


def patch(gray: np.ndarray, origin: np.ndarray, ex: np.ndarray, up: np.ndarray, u0: float, u1: float, v0: float,
          v1: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample gray at source scale over u in [u0, u1] (along ex), v in [v0, v1] (along up; row 0 = v1, the top).
    Returns (patch, M) with M mapping patch (col, row) -> frame (x, y)."""
    w, h = max(2, int(round(u1 - u0))), max(2, int(round(v1 - v0)))
    # frame = origin + (u0 + col) * ex + (v1 - row) * up
    m = np.array([[ex[0], -up[0], origin[0] + u0 * ex[0] + v1 * up[0]],
                  [ex[1], -up[1], origin[1] + u0 * ex[1] + v1 * up[1]]], np.float64)
    out = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, m


def to_frame(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def hessian_lines(img: np.ndarray, sigma: float, max_angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Scale-normalised line strength of near-horizontal (valley, ridge) lines: dark lines, bright lines."""
    g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), sigma)
    ixx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    iyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    ixy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    root = np.sqrt((ixx - iyy) ** 2 + 4 * ixy**2)
    l1, l2 = (ixx + iyy + root) / 2, (ixx + iyy - root) / 2  # l1 >= l2
    # direction of the l1 eigenvector; a horizontal line has its strongest curvature vertical
    th1 = 0.5 * np.arctan2(2 * ixy, ixx - iyy)
    th2 = th1 + np.pi / 2
    tol = math.cos(math.radians(90 - max_angle_deg))  # |sin| of the curvature direction must exceed this
    norm = sigma**2
    valley = np.where(np.abs(np.sin(th1)) >= tol, np.clip(l1 - np.abs(l2), 0, None), 0) * norm
    ridge = np.where(np.abs(np.sin(th2)) >= tol, np.clip(-l2 - np.abs(l1), 0, None), 0) * norm
    return valley, ridge


def _fit_curve(cols: np.ndarray, rows: np.ndarray, w: np.ndarray, n: int = 12) -> np.ndarray:
    deg = 2 if np.ptp(cols) > 8 and cols.size > 6 else 1
    coef = np.polyfit(cols, rows, deg, w=np.sqrt(w))
    u = np.linspace(cols.min(), cols.max(), n)
    return np.stack([u, np.polyval(coef, u)], axis=1)


def forehead_creases(gray: np.ndarray, lm: np.ndarray, eye_l: np.ndarray, eye_r: np.ndarray, iod: float, cc) -> dict:
    """Crease curves (frame px) on one frame. cc = config.creases."""
    brow = np.concatenate([lm[list(BROW_L)], lm[list(BROW_R)]])
    origin = brow.mean(0)
    ex, up = upright_frame(origin, eye_l, eye_r)
    height = float((lm[FOREHEAD_TOP] - origin) @ up)
    v0, v1 = cc.brow_margin_iod * iod, height
    half_w = cc.width_iod * iod / 2
    if v1 - v0 < 0.15 * iod:
        return {"curves": [], "strengths": []}
    img, m = patch(gray, origin, ex, up, -half_w, half_w, v0, v1)
    valley, _ = hessian_lines(img, max(1.0, cc.ridge_sigma_iod * iod), cc.max_angle_deg)
    mask = (valley >= cc.min_strength).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    found = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if w < cc.min_length_iod * iod or w < 3 * h:
            continue
        rr, cc_ = np.nonzero(lab == k)
        wts = valley[rr, cc_]
        curve = _fit_curve(cc_.astype(float), rr.astype(float), wts)
        found.append((float(wts.mean() * w), to_frame(m, curve)))
    found.sort(key=lambda x: -x[0])
    found = found[: cc.max_curves]
    return {"curves": [c for _, c in found], "strengths": [s for s, _ in found]}


def glasses_rim(gray: np.ndarray, lm: np.ndarray, eye_l: np.ndarray, eye_r: np.ndarray, iod: float, gc) -> dict:
    """Rim line of the glasses on one frame: {tilt (deg, + clockwise) or nan, bridge response, points}."""
    origin = (eye_l + eye_r) / 2
    ex, up = upright_frame(origin, eye_l, eye_r)
    img, m = patch(gray, origin, ex, up, -1.3 * iod, 1.3 * iod, -0.4 * iod, 0.8 * iod)
    valley, ridge = hessian_lines(img, max(1.0, gc.sigma_iod * iod), gc.max_angle_deg)
    line = np.maximum(valley, ridge)
    h, w = line.shape
    cx = w / 2
    row_v = 0.8 * iod - np.arange(h)  # v (up) of each patch row
    bridge_x = slice(int(cx - gc.bridge_half_width_iod * iod), int(cx + gc.bridge_half_width_iod * iod) + 1)
    bridge_rows = (row_v >= gc.bridge_v_iod[0] * iod) & (row_v <= gc.bridge_v_iod[1] * iod)
    prof = line[:, bridge_x].mean(1)
    prof[~bridge_rows] = 0
    r_bridge = int(np.argmax(prof))
    response = float(prof[r_bridge])
    out = {"tilt": float("nan"), "bridge": response, "points": None}
    if response < gc.bridge_min:
        return out
    band = gc.rim_band_iod * iod
    r0, r1 = max(0, int(r_bridge - band)), min(h, int(r_bridge + band) + 1)
    cols = np.arange(w)
    lens = (np.abs(cols - cx) >= gc.lens_from_iod[0] * iod) & (np.abs(cols - cx) <= gc.lens_from_iod[1] * iod)
    sub = line[r0:r1][:, lens]
    best = np.argmax(sub, axis=0)
    strength = sub[best, np.arange(sub.shape[1])]
    keep = strength >= gc.point_min
    if keep.sum() < gc.min_points_share * lens.sum():
        return out
    xs, ys = cols[lens][keep].astype(float), (best[keep] + r0).astype(float)
    left, right = xs < cx, xs >= cx
    if left.sum() < 4 or right.sum() < 4:
        return out
    # robust line: least squares, then refit without points more than rim_resid_px off
    coef = np.polyfit(xs, ys, 1)
    res = np.abs(np.polyval(coef, xs) - ys)
    ok = res <= max(gc.rim_resid_iod * iod, 1.5)
    if ok.sum() < 8:
        return out
    coef = np.polyfit(xs[ok], ys[ok], 1)
    # rows grow downward on the face (-v), cols along ex: slope in patch == slope relative to the eye line
    rel = math.degrees(math.atan(coef[0]))
    eye_angle = math.degrees(math.atan2(eye_r[1] - eye_l[1], eye_r[0] - eye_l[0]))
    out["tilt"] = eye_angle + rel
    u = np.array([xs[ok].min(), xs[ok].max()])
    out["points"] = to_frame(m, np.stack([u, np.polyval(coef, u)], axis=1))
    return out


def run(job: Job) -> dict:
    from scope.stages.s14_closeups import crease_lines

    cc, gc = job.cfg.creases, job.cfg.creases.glasses
    ingest = job.read_json("ingest.json")
    fps, nf, W, H = ingest["fps"], ingest["numFrames"], ingest["width"], ingest["height"]
    ch = job.read_npz("face_channels.npz")
    glm = np.load(job.path("guest_landmarks.npy"))
    brow, iod = ch["brow_raise"], ch["iod_px"]
    eye_l = np.stack([ch["eye_l_x"], ch["eye_l_y"]], 1)
    eye_r = np.stack([ch["eye_r_x"], ch["eye_r_y"]], 1)
    has = ~np.isnan(iod)
    scan = has & (np.nan_to_num(brow, nan=-np.inf) >= cc.scan_brow_sd)
    tilt = np.full(nf, np.nan)
    bridge = np.full(nf, np.nan)
    creases: dict[str, list] = {}
    dbg = DebugVideo(job.debug_dir / "s09_creases.mp4", fps, 640, 360, 640, job.cfg.debug.video_crf) \
        if job.debug and scan.any() else None
    rim_examples: list[np.ndarray] = []
    for i, bgr in frames(job.path("working.mp4"), "bgr24"):
        if not has[i]:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        g = glasses_rim(gray, glm[i], eye_l[i], eye_r[i], float(iod[i]), gc)
        tilt[i], bridge[i] = g["tilt"], g["bridge"]
        if job.debug and g["points"] is not None and len(rim_examples) < 4 and i % 50 == 0:
            rim_examples.append(_rim_tile(bgr, glm[i], g))
        if not scan[i]:
            continue
        res = forehead_creases(gray, glm[i], eye_l[i], eye_r[i], float(iod[i]), cc)
        creases[str(i)] = [[[round(float(x), 1), round(float(y), 1)] for x, y in c] for c in res["curves"]]
        if dbg:
            fallback = crease_lines(glm[i], eye_l[i], eye_r[i], tuple(job.cfg.closeups.crease_offsets_eye_widths))
            dbg.write(_crease_tile(bgr, glm[i], res["curves"], fallback, i, fps, float(brow[i])))
    if dbg:
        dbg.close()
    share = float(np.mean(~np.isnan(tilt[has]))) if has.any() else 0.0
    if share < gc.min_share:
        tilt[:] = np.nan
    np.savez(job.path("glasses.npz"), glasses_rim_tilt_deg=tilt.astype(np.float32),
             bridge_response=bridge.astype(np.float32))
    with_two = sum(len(v) >= 2 for v in creases.values())
    job.write_json("creases.json", {"scanBrowSd": cc.scan_brow_sd, "framesScanned": len(creases),
                                    "framesWithTwoOrMore": with_two, "glassesShare": round(share, 3),
                                    "frames": creases})
    if job.debug and rim_examples:
        h = min(t.shape[0] for t in rim_examples)  # tiles near the frame edge are cropped shorter
        tiles = [cv2.resize(t, (max(1, round(t.shape[1] * h / t.shape[0])), h)) for t in rim_examples]
        cv2.imwrite(str(job.debug_dir / "s09_glasses.png"), np.hstack(tiles))
    del W, H
    return {"framesScanned": len(creases), "framesWithTwoOrMoreCreases": with_two, "glassesShare": round(share, 3),
            "glasses": bool(share >= gc.min_share)}


def _crease_tile(bgr, lm, curves, fallback, i, fps, brow) -> np.ndarray:
    x0, y0 = lm.min(0)
    x1, _ = lm.max(0)
    fw = x1 - x0
    top = lm[FOREHEAD_TOP][1]
    bx0, bx1 = int(max(0, x0 - 0.1 * fw)), int(min(bgr.shape[1], x1 + 0.1 * fw))
    by0 = int(max(0, top - 0.25 * fw))
    by1 = int(min(bgr.shape[0], lm[list(BROW_L) + list(BROW_R)][:, 1].max() + 0.35 * fw))
    crop = bgr[by0:by1, bx0:bx1].copy()
    s = min(640 / max(1, crop.shape[1]), 360 / max(1, crop.shape[0]))  # display only
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

    def pl(pts, color, t):
        p = ((np.asarray(pts) - [bx0, by0]) * s).astype(np.int32)
        cv2.polylines(crop, [p], False, color, t, cv2.LINE_AA)

    for f in fallback:
        pl(f, (150, 150, 150), 1)
    for c in curves:
        pl(c, (82, 217, 169), 2)
    out = np.zeros((360, 640, 3), np.uint8)
    out[: crop.shape[0], : crop.shape[1]] = crop
    cv2.putText(out, f"{i / fps:.2f}s f{i} brow {brow:+.1f} SD  ridge curves {len(curves)}", (8, 350),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _rim_tile(bgr, lm, g) -> np.ndarray:
    x0, y0 = lm.min(0).astype(int)
    x1, y1 = lm.max(0).astype(int)
    crop = bgr[max(0, y0 - 20) : y1, max(0, x0 - 20) : x1 + 20].copy()
    p = (g["points"] - [max(0, x0 - 20), max(0, y0 - 20)]).astype(np.int32)
    cv2.line(crop, tuple(p[0]), tuple(p[1]), (82, 217, 169), 2, cv2.LINE_AA)
    cv2.putText(crop, f"rim {g['tilt']:+.1f} deg", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (82, 217, 169), 2)
    return cv2.resize(crop, (320, int(320 * crop.shape[0] / max(1, crop.shape[1]))))[:400]


STAGE = Stage(
    name="s09_creases",
    run=run,
    outputs=["creases.json", "glasses.npz"],
    config_keys=["creases", "closeups.crease_offsets_eye_widths", "debug"],
    depends=["s01_ingest", "s07_guest"],
    full_only=True,
)

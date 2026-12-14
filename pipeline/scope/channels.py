"""Ordered registry of the per-frame channels stored in tracks.f32.

This file is the single source of truth: `scope types` exports it to web/src/types/channels.ts.
tracks.f32 is little-endian float32, shaped [numChannels, numFrames], NaN where the face is not visible.
A file holds the channels of its profile, in registry order; readers look channels up by name
from tracksMeta.channelNames, never by a fixed index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Group = Literal["core", "display", "extended"]


@dataclass(frozen=True)
class Channel:
    name: str
    unit: str
    group: Group
    description: str


def _c(name: str, unit: str, group: Group, description: str) -> Channel:
    return Channel(name, unit, group, description)


CHANNELS: tuple[Channel, ...] = (
    # --- core (fast profile) ---
    _c("face_x", "px", "core", "Face box left edge, working-copy pixels"),
    _c("face_y", "px", "core", "Face box top edge"),
    _c("face_w", "px", "core", "Face box width"),
    _c("face_h", "px", "core", "Face box height"),
    _c("iod_px", "px", "core", "Distance between eye centres; normalises everything"),
    _c("eye_l_x", "px", "core", "Centre (eye-contour centroid) of the eye on the image's left"),
    _c("eye_l_y", "px", "core", "Centre (eye-contour centroid) of the eye on the image's left"),
    _c("eye_r_x", "px", "core", "Centre (eye-contour centroid) of the eye on the image's right"),
    _c("eye_r_y", "px", "core", "Centre (eye-contour centroid) of the eye on the image's right"),
    _c("mouth_cx", "px", "core", "Mouth box centre"),
    _c("mouth_cy", "px", "core", "Mouth box centre"),
    _c("head_yaw_deg", "deg", "core", "3-D yaw from the face transformation matrix"),
    _c("head_pitch_deg", "deg", "core", "3-D pitch from the face transformation matrix"),
    _c("head_roll_deg", "deg", "core", "3-D roll from the face transformation matrix"),
    _c("lens_tilt_deg", "deg", "core", "2-D angle of the eye-centre line; + = clockwise on screen"),
    _c("mouth_flow_px_fr", "px/frame", "core", "Mean optical-flow magnitude in the mouth box"),
    _c("mouth_flow_iod_s", "iod/s", "core", "Mouth flow in eye-distances per second (comparable across clips)"),
    _c("brow_raise", "SD", "core", "Brow raise vs the guest's own median, in SDs of the guest's brow score"),
    _c("smile", "score", "core", "Smile vs the guest's own median"),
    _c("palms_open_score", "score", "core", "Both palms open, 0..1 (needed for close-up 05)"),
    _c("landmark_conf", "0..1", "core", "Landmark confidence; overlays hide when low"),
    # --- display (smoothed in Python; the player never smooths) ---
    _c("disp_pitch_hz", "Hz", "display", "Smoothed guest pitch for the dial; NaN when unvoiced"),
    _c("disp_pitch_pct", "%", "display", "Pitch change vs the guest's median"),
    _c("disp_tilt_deg", "deg", "display", "Smoothed lens tilt for the angle tag"),
    _c("disp_mouth_px_fr", "px/frame", "display", "Smoothed mouth motion for the readout"),
    # how sure each readout is (scope.quality; shown only with transparency.show_uncertainty)
    _c("disp_pitch_unc_hz", "Hz", "display", "Pitch +-: median disagreement of two independent trackers nearby"),
    _c("disp_tilt_unc_deg", "deg", "display", "Lens tilt +-: robust frame-to-frame scatter around the shown value"),
    _c("disp_mouth_unc_px_fr", "px/frame", "display", "Mouth motion +-: robust scatter around the shown value"),
    # --- extended (full profile, appended) ---
    # AU intensities are MediaPipe blendshape proxies, 0..1 (scope.stages.s07_guest.AU_BLENDSHAPES), not a FACS coder
    _c("au1", "0..1", "extended", "Inner brow raiser (blendshape browInnerUp)"),
    _c("au2", "0..1", "extended", "Outer brow raiser (browOuterUp L/R)"),
    _c("au4", "0..1", "extended", "Brow lowerer (browDown L/R)"),
    _c("au6", "0..1", "extended", "Cheek raiser (cheekSquint L/R)"),
    _c("au12", "0..1", "extended", "Lip corner puller (mouthSmile L/R)"),
    _c("au15", "0..1", "extended", "Lip corner depressor (mouthFrown L/R)"),
    _c("au17", "0..1", "extended", "Chin raiser (mouthShrugLower)"),
    _c("au24", "0..1", "extended", "Lip pressor (mouthPress L/R)"),
    _c("au26", "0..1", "extended", "Jaw drop (jawOpen)"),
    _c("mouth_flow_stab_px_fr", "px/frame", "extended", "Mouth flow minus the head's own (affine) motion"),
    _c("glasses_rim_tilt_deg", "deg", "extended", "Glasses rim line tilt; + = clockwise; NaN = no glasses"),
    _c("shoulder_shrug_vel", "iod/s", "extended", "Upward velocity of the shoulders (MediaPipe Pose)"),
    _c("hand_energy", "iod/s", "extended", "Mean speed of the visible wrists (MediaPipe Pose)"),
)

CHANNEL_NAMES: tuple[str, ...] = tuple(c.name for c in CHANNELS)
BY_NAME: dict[str, Channel] = {c.name: c for c in CHANNELS}


def channels_for(profile: Literal["fast", "full"]) -> list[str]:
    """Channel names stored for a profile, in registry order."""
    groups = {"core", "display"} | ({"extended"} if profile == "full" else set())
    return [c.name for c in CHANNELS if c.group in groups]


def _check_unique() -> None:
    if len(set(CHANNEL_NAMES)) != len(CHANNEL_NAMES):
        raise RuntimeError("duplicate channel names in channels.py")


_check_unique()

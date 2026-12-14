// Everything the live screen shows, as pure functions of (analysis, tracks, source time).
// "Needle eases with 120 ms lag" and "numbers tween" are sampling at t − lag and interpolating between frames
//, never state.
import type { Tracks } from "../lib/tracks";
import type { Analysis, EventCard, EvidenceItem, Word } from "../types/analysis";
import type { ChannelName } from "../types/channels";

export const NEEDLE_LAG_S = 0.12;

export function fmtTime(t: number): string {
  const s = Math.max(0, t);
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  return `${String(m).padStart(2, "0")}:${rest.toFixed(2).padStart(5, "0")}`;
}

export function fmtSigned(v: number, digits = 0): string {
  const r = Number(v.toFixed(digits));
  const s = Math.abs(r).toFixed(digits);
  return r > 0 ? `+${s}` : r < 0 ? `−${s}` : s;
}

/** Linear interpolation of a channel between frames; NaN if either neighbour is NaN. */
export function sample(tracks: Tracks, name: ChannelName, t: number, fps: number): number {
  if (!tracks.has(name)) return Number.NaN;
  const x = Math.max(0, Math.min(tracks.numFrames - 1, t * fps));
  const i = Math.floor(x);
  const a = tracks.value(name, i);
  const b = tracks.value(name, Math.min(tracks.numFrames - 1, i + 1));
  const f = x - i;
  if (Number.isNaN(a) || Number.isNaN(b)) return f < 0.5 ? a : b;
  return a + (b - a) * f;
}

export function frameAt(t: number, fps: number, numFrames: number): number {
  return Math.max(0, Math.min(numFrames - 1, Math.round(t * fps)));
}

/** Audio frames are every hopS: level and pitch at time t. */
export function audioAt(a: Analysis, t: number): { levelDbfs: number; f0Hz: number | null } {
  const i = Math.max(0, Math.min(a.audio.levelDbfs.length - 1, Math.round(t / a.audio.hopS)));
  return { levelDbfs: a.audio.levelDbfs[i] ?? -100, f0Hz: a.audio.f0Hz[i] ?? null };
}

function inSpans(spans: { startS: number; endS: number }[], t: number): boolean {
  // spans are sorted; binary search
  let lo = 0;
  let hi = spans.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const s = spans[mid]!;
    if (t < s.startS) hi = mid - 1;
    else if (t > s.endS) lo = mid + 1;
    else return true;
  }
  return false;
}

export function guestTurnAt(a: Analysis, t: number): boolean {
  return a.turns.some((tr) => tr.speakerId === a.guest.speakerId && tr.startS <= t && t <= tr.endS);
}

export type Badge = "guest" | "pause" | "cutaway" | null;

export function badgeAt(a: Analysis, tracks: Tracks, t: number): Badge {
  const shot = a.shots.find((s) => s.startS <= t && t < s.endS);
  const faceSeen = !Number.isNaN(tracks.value("face_x", frameAt(t, a.source.fps, tracks.numFrames)));
  if (shot?.kind === "cutaway" || !faceSeen) return "cutaway";
  if (!guestTurnAt(a, t)) return null;
  return inSpans(a.quietIntervals, t) ? "pause" : "guest";
}

/** The latest event card at or before t (cards stay up until the next one). */
export function eventAt(a: Analysis, t: number): { card: EventCard; index: number } | null {
  let best: { card: EventCard; index: number } | null = null;
  a.events.forEach((card, index) => {
    if (card.atS <= t + 1e-6) best = { card, index };
  });
  return best;
}

export interface SubtitleLine {
  words: Word[];
  startS: number;
  endS: number;
}

/** Words grouped into subtitle lines: one speaker, at most maxChars, broken at sentence ends and pauses. */
export function subtitleLines(words: Word[], maxChars = 52, gapS = 0.9): SubtitleLine[] {
  const lines: SubtitleLine[] = [];
  let cur: Word[] = [];
  const flush = () => {
    if (cur.length) lines.push({ words: cur, startS: cur[0]!.startS, endS: cur[cur.length - 1]!.endS });
    cur = [];
  };
  for (const w of words) {
    const prev = cur[cur.length - 1];
    const len = cur.reduce((n, x) => n + x.text.length + 1, 0);
    if (prev && (prev.speakerId !== w.speakerId || w.startS - prev.endS > gapS || len + w.text.length > maxChars)) {
      flush();
    }
    cur.push(w);
    if (/[.!?]["”’)]?$/.test(w.text)) flush();
  }
  flush();
  return lines;
}

export function lineAt(lines: SubtitleLine[], t: number, holdS = 0.6): SubtitleLine | null {
  let best: SubtitleLine | null = null;
  for (const l of lines) {
    if (l.startS - 0.05 <= t && t <= l.endS + holdS) best = l;
    if (l.startS > t) break;
  }
  return best;
}

/** Pitch dial range from the guest's median (reel: 119 Hz median on an 80-230 Hz dial). */
export function dialRange(baselineHz: number): [number, number] {
  const lo = Math.max(50, Math.round((baselineHz * 0.67) / 10) * 10);
  const hi = Math.round((baselineHz * 1.93) / 10) * 10;
  return [lo, hi];
}

export interface PitchReadout {
  active: boolean; // guest turn
  hz: number | null; // displayed value (unvoiced -> null)
  needleHz: number | null; // lagged value for the needle
  pct: number | null;
  levelDbfs: number;
}

export function pitchAt(a: Analysis, tracks: Tracks, t: number): PitchReadout {
  const fps = a.source.fps;
  const hz = sample(tracks, "disp_pitch_hz", t, fps);
  const lag = sample(tracks, "disp_pitch_hz", t - NEEDLE_LAG_S, fps);
  const pct = sample(tracks, "disp_pitch_pct", t, fps);
  return {
    active: guestTurnAt(a, t),
    hz: Number.isNaN(hz) ? null : hz,
    needleHz: Number.isNaN(lag) ? (Number.isNaN(hz) ? null : hz) : lag,
    pct: Number.isNaN(pct) ? null : pct,
    levelDbfs: audioAt(a, t).levelDbfs,
  };
}

export interface FaceGeom {
  visible: boolean;
  box: [number, number, number, number]; // source px
  eyeL: [number, number];
  eyeR: [number, number];
  mouth: [number, number];
  iod: number;
  tiltDeg: number;
  mouthPxFr: number;
}

export function faceAt(a: Analysis, tracks: Tracks, t: number): FaceGeom {
  const fps = a.source.fps;
  const v = (n: ChannelName): number => sample(tracks, n, t, fps);
  const box: [number, number, number, number] = [v("face_x"), v("face_y"), v("face_w"), v("face_h")];
  const tilt = v("disp_tilt_deg");
  return {
    visible: box.every((x) => !Number.isNaN(x)) && !Number.isNaN(tilt),
    box,
    eyeL: [v("eye_l_x"), v("eye_l_y")],
    eyeR: [v("eye_r_x"), v("eye_r_y")],
    mouth: [v("mouth_cx"), v("mouth_cy")],
    iod: v("iod_px"),
    tiltDeg: tilt,
    mouthPxFr: v("disp_mouth_px_fr"),
  };
}

/** "How sure" values of the live readouts at t (transparency.showUncertainty), null where not measured. */
export interface Uncertainty {
  pitchHz: number | null;
  tiltDeg: number | null;
  mouthPxFr: number | null;
}

export function uncertaintyAt(a: Analysis, tracks: Tracks, t: number): Uncertainty | null {
  if (!a.transparency?.showUncertainty) return null;
  const fps = a.source.fps;
  const v = (n: ChannelName): number | null => {
    const x = sample(tracks, n, t, fps);
    return Number.isNaN(x) ? null : x;
  };
  return { pitchHz: v("disp_pitch_unc_hz"), tiltDeg: v("disp_tilt_unc_deg"), mouthPxFr: v("disp_mouth_unc_px_fr") };
}

/** The evidence item whose stats speak for a card or close-up: the first cited item that has stats. */
export function citedStats(a: Analysis, ids: string[]): EvidenceItem | null {
  for (const id of ids) {
    const e = a.evidence.find((x) => x.id === id);
    if (e?.stats) return e;
  }
  return null;
}

/** Downsampled level envelope for the timeline waveform: one value (0..1) per bar. */
export function levelBars(a: Analysis, bars: number, floorDbfs = -60): number[] {
  const lv = a.audio.levelDbfs;
  const per = Math.max(1, Math.floor(lv.length / bars));
  const out: number[] = [];
  for (let b = 0; b < bars; b++) {
    let m = floorDbfs;
    for (let i = b * per; i < Math.min(lv.length, (b + 1) * per); i++) m = Math.max(m, lv[i] ?? floorDbfs);
    out.push(Math.max(0, Math.min(1, (m - floorDbfs) / -floorDbfs)));
  }
  return out;
}

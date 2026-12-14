// The edit list: maps output time to a mode and a source time.
//   LIVE     source advances 1:1                         Screen 1
//   SLOWING  source advances at the close-up's slowRate  close-up layout, crop zooming in, "SLOW 1/8×"
//   FREEZE   source held on freezeS for holdS            "FREEZE FRAME", overlay draws on, countdown
//   RESUME   source ramps back to 1× over resumeRampS    cross-fade back to Screen 1
//   FINAL    held on the last frame                      CUTAWAY cross-fade, then Screen 3
//   ABOUT    held on the last frame                      "About these numbers" (only with transparency.showAboutScreen)
// Pure: the web host and Remotion both call it, so they agree frame for frame.
import type { Analysis, CloseUp } from "../types/analysis";
import type { Box } from "./media";

export type Mode = "LIVE" | "SLOWING" | "FREEZE" | "RESUME" | "FINAL" | "ABOUT";

export interface Segment {
  mode: Mode;
  out0: number;
  out1: number;
  src0: number;
  src1: number;
  rate: number; // source seconds per output second (LIVE 1, SLOWING slowRate, otherwise 0 / ramp)
  closeUp: number | null; // 1-based close-up index
}

export interface EditState {
  mode: Mode;
  seg: Segment;
  segIndex: number;
  u: number; // output seconds into the segment
  p: number; // 0..1 progress through the segment
  sourceTime: number;
  closeUp: CloseUp | null;
}

const EPS = 1e-9;

export function buildEditList(a: Analysis): Segment[] {
  const segs: Segment[] = [];
  const R = a.timing.resumeRampS;
  const dur = a.source.durationS;
  let out = 0;
  let src = 0;
  const push = (mode: Mode, d: number, s0: number, s1: number, rate: number, closeUp: number | null) => {
    if (d <= EPS) return;
    segs.push({ mode, out0: out, out1: out + d, src0: s0, src1: s1, rate, closeUp });
    out += d;
  };
  for (const c of [...a.closeUps].sort((x, y) => x.atS - y.atS)) {
    const start = Math.max(src, Math.min(c.atS, c.freezeS));
    if (start > src) push("LIVE", start - src, src, start, 1, null);
    const freeze = Math.max(start, c.freezeS);
    push("SLOWING", (freeze - start) / c.slowRate, start, freeze, c.slowRate, c.index);
    push("FREEZE", c.holdS, freeze, freeze, 0, c.index);
    const after = Math.min(dur, freeze + R / 2); // speed ramps 0 -> 1 over R: covers R/2 source seconds
    push("RESUME", R, freeze, after, 0.5, c.index);
    src = after;
  }
  if (dur > src) push("LIVE", dur - src, src, dur, 1, null);
  push("FINAL", a.timing.crossfadeS + a.timing.finalScreenS, dur, dur, 0, null);
  if (a.transparency?.showAboutScreen) push("ABOUT", a.timing.crossfadeS + a.transparency.aboutScreenS, dur, dur, 0, null);
  return segs;
}

export function totalDuration(segs: Segment[]): number {
  return segs.length ? segs[segs.length - 1]!.out1 : 0;
}

function sourceIn(seg: Segment, u: number): number {
  switch (seg.mode) {
    case "LIVE":
      return seg.src0 + u;
    case "SLOWING":
      return seg.src0 + u * seg.rate;
    case "RESUME": {
      const R = seg.out1 - seg.out0;
      return seg.src0 + (R > 0 ? (u * u) / (2 * R) : 0);
    }
    default:
      return seg.src0;
  }
}

export function stateAt(a: Analysis, segs: Segment[], outputTime: number): EditState {
  const t = Math.max(0, Math.min(totalDuration(segs) - EPS, outputTime));
  let lo = 0;
  let hi = segs.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (segs[mid]!.out0 <= t) lo = mid;
    else hi = mid - 1;
  }
  const seg = segs[lo]!;
  const u = t - seg.out0;
  const d = seg.out1 - seg.out0;
  return {
    mode: seg.mode,
    seg,
    segIndex: lo,
    u,
    p: d > 0 ? Math.max(0, Math.min(1, u / d)) : 1,
    sourceTime: Math.min(a.source.durationS, sourceIn(seg, u)),
    closeUp: seg.closeUp ? (a.closeUps.find((c) => c.index === seg.closeUp) ?? null) : null,
  };
}

/** Output time at which a source time is shown live (for scrubbing by source time and jumping). */
export function outputForSource(segs: Segment[], sourceTime: number): number {
  for (const s of segs) {
    if (s.mode === "LIVE" && s.src0 - EPS <= sourceTime && sourceTime <= s.src1 + EPS) {
      return s.out0 + (sourceTime - s.src0);
    }
  }
  const after = segs.find((s) => s.src0 >= sourceTime);
  return after ? after.out0 : totalDuration(segs);
}

/** Output time where close-up `index` starts slowing down. */
export function closeUpStart(segs: Segment[], index: number): number {
  return segs.find((s) => s.closeUp === index)?.out0 ?? 0;
}

/** Interpolated lead-in frame for a SLOWING state (full profile, display only): the frame nearest the
 * source time, plus its sharper detail layer. Null when the close-up has none or the time is off its grid. */
export interface SlowFrame {
  still: string;
  detail: { still: string; box: Box } | undefined;
}

export function slowFrameAt(st: EditState): SlowFrame | null {
  const sc = st.mode === "SLOWING" ? st.closeUp?.slowClip : undefined;
  if (!sc) return null;
  const n = sc.frames.length;
  const i = Math.max(0, Math.min(n - 1, Math.round((st.sourceTime - sc.t0S) / sc.stepS)));
  if (Math.abs(st.sourceTime - (sc.t0S + i * sc.stepS)) > sc.stepS) return null;
  const d = sc.detail?.[i];
  return { still: sc.frames[i]!, detail: d && sc.detailBox ? { still: d, box: sc.detailBox as Box } : undefined };
}

export const easeInOut = (x: number): number => {
  const c = Math.max(0, Math.min(1, x));
  return c < 0.5 ? 2 * c * c : 1 - (-2 * c + 2) ** 2 / 2;
};

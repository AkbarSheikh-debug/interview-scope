// Host clock for the edit list (web only; Remotion renders frame by frame and needs none of this).
//   LIVE     the <video> is the clock (audio on, 1×), so audio and picture stay in sync
//   SLOWING  the <video> plays muted at the close-up's slow rate; output time follows it
//   FREEZE   the <video> is paused on the freeze frame; output time follows the wall clock
//   RESUME   the <video> plays muted with its rate ramping 0 -> 1; output time follows the wall clock
//   FINAL    paused on the last frame; wall clock until the end
import type { Analysis } from "../types/analysis";
import { type EditState, type Segment, stateAt, totalDuration } from "../player/editlist";

/** The subset of HTMLVideoElement the clock drives (a fake in tests). */
export interface VideoLike {
  currentTime: number;
  paused: boolean;
  muted: boolean;
  playbackRate: number;
  play(): Promise<void> | void;
  pause(): void;
}

const MIN_RATE = 0.0625; // lowest playbackRate browsers accept
const DRIFT_S = 0.25;

function run(v: VideoLike, rate: number, muted: boolean): void {
  const r = Math.max(MIN_RATE, rate);
  if (v.playbackRate !== r) v.playbackRate = r;
  if (v.muted !== muted) v.muted = muted;
  if (v.paused) void Promise.resolve(v.play()).catch(() => undefined);
}

function hold(v: VideoLike, at: number): void {
  if (!v.paused) v.pause();
  if (Math.abs(v.currentTime - at) > 0.02) v.currentTime = at;
}

/** Put the video in the state a mode needs (play/pause, rate, mute, drift correction). */
function configure(a: Analysis, st: EditState, v: VideoLike): void {
  const s = st.seg;
  switch (st.mode) {
    case "LIVE":
      if (Math.abs(v.currentTime - st.sourceTime) > DRIFT_S) v.currentTime = st.sourceTime;
      run(v, 1, false);
      return;
    case "SLOWING":
      if (Math.abs(v.currentTime - st.sourceTime) > DRIFT_S * s.rate + 0.05) v.currentTime = st.sourceTime;
      run(v, s.rate, true);
      return;
    case "FREEZE":
      hold(v, st.sourceTime);
      return;
    case "RESUME": {
      const R = s.out1 - s.out0;
      run(v, R > 0 ? st.u / R : 1, true);
      return;
    }
    case "FINAL":
    case "ABOUT":
      hold(v, Math.max(0, a.source.durationS - 1 / a.source.fps));
  }
}

/** One display-frame step: returns the new output time and puts the video in the state the new time needs. */
export function step(a: Analysis, segs: Segment[], out: number, dt: number, v: VideoLike | null): number {
  const end = totalDuration(segs);
  if (!v) return Math.min(end, out + dt); // no video (reel fixture): wall clock throughout
  const st = stateAt(a, segs, out);
  configure(a, st, v);
  const s = st.seg;
  const cap = out + Math.max(dt, 0) + 0.25; // never jump more than a few frames
  let next: number;
  if (st.mode === "LIVE" || st.mode === "SLOWING") {
    // the video is the clock; never step backwards (a seek that has not landed yet)
    const follow = s.out0 + (v.currentTime - s.src0) / (st.mode === "LIVE" ? 1 : s.rate);
    next = Math.max(out, Math.min(follow, cap));
  } else {
    next = out + dt;
  }
  next = Math.min(end, next);
  const after = stateAt(a, segs, next);
  if (after.segIndex !== st.segIndex) configure(a, after, v);
  return next;
}

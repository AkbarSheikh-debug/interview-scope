// The player never owns a video element: the host injects how to draw source frames.
// Web: one real <video> for the stage plus canvas tiles that copy from it. Remotion: <OffthreadVideo> per slot.
import type { ComponentType } from "react";

/** A region of the source frame, in source pixels: [x, y, w, h]. */
export type Box = [number, number, number, number];

export interface VideoSlotProps {
  /** Source time to show (seconds). */
  t: number;
  /** The part of the source frame to fill the slot with (aspect is kept; letterboxing never happens because
   * callers pass boxes at the slot's aspect). */
  view: Box;
  width: number;
  height: number;
  /** The main stage (plays audio during LIVE); other slots are silent copies. */
  main?: boolean;
  /** A PNG still to show instead of decoding video (freeze frames). */
  still?: string;
  /** The part of the source frame the still covers, in source pixels (default: the whole frame). Used by the
   * interpolated slow-motion detail layer. */
  stillBox?: Box;
}

export interface MediaSlots {
  Video: ComponentType<VideoSlotProps>;
}

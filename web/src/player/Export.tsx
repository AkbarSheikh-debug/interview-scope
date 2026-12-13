// Export frames: what Remotion renders and what web/scripts/safezone-check.mjs
// measures. `wide` is the reel's 1920×1080 layout scaled into an inset so every text sits at least 64 px inside the
// frame edges (Shorts/Reels/YouTube buttons and captions); `vertical` is the 1080×1920 layout (Vertical.tsx).
import type { ReactNode } from "react";
import type { Tracks } from "../lib/tracks";
import type { Analysis } from "../types/analysis";
import type { Overlays } from "./Live";
import type { MediaSlots } from "./media";
import { Player } from "./Player";
import { L, T } from "./theme";
import { VerticalPlayer } from "./Vertical";
import { type ExportLayout, exportSize, WIDE_INSET, wideFit } from "./layout";

export { type ExportLayout, exportSize, WIDE_INSET };

export interface ExportFrameProps {
  layout: ExportLayout;
  analysis: Analysis;
  tracks: Tracks;
  outputTime: number;
  media: MediaSlots;
  overlays?: Overlays;
}

export function ExportFrame({ layout, ...p }: ExportFrameProps): ReactNode {
  if (layout === "vertical") return <VerticalPlayer {...p} />;
  const f = wideFit();
  return (
    <div style={{ width: L.W, height: L.H, position: "relative", overflow: "hidden", background: T.bg }}>
      <div style={{ position: "absolute", left: f.x, top: f.y }}>
        <Player {...p} width={L.W * f.s} />
      </div>
    </div>
  );
}

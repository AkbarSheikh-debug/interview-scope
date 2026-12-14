// The player: a pure function of (analysis, tracks, outputTime). It draws one 1920×1080 design frame and
// scales it to `width`. Hosts (web app, Remotion) own the clock and inject the video slots (media.ts).
// The edit list maps output time to a mode; the stage video is drawn once and the three screens are layered
// over it with opacities computed from the edit state (no CSS transitions).
import { type CSSProperties, type ReactNode, useMemo } from "react";
import type { Tracks } from "../lib/tracks";
import type { Analysis } from "../types/analysis";
import { CloseUpScreen, stageView } from "./CloseUp";
import { levelBars, subtitleLines } from "./derive";
import { buildEditList, easeInOut, type EditState, slowFrameAt, stateAt } from "./editlist";
import { FinalScreen } from "./Final";
import { AboutBody } from "./About";
import { ALL_OVERLAYS, Header, LiveScreen, type Overlays, SourceCredit, StageVideo, TruthPill } from "./Live";
import type { MediaSlots } from "./media";
import { L, T } from "./theme";

export interface PlayerProps {
  analysis: Analysis;
  tracks: Tracks;
  /** Seconds on the output timeline. */
  outputTime: number;
  media: MediaSlots;
  /** Rendered width in CSS px; the design frame is 1920×1080. */
  width?: number;
  overlays?: Overlays;
}

export interface Layers {
  live: number;
  closeUp: number;
  final: number;
  /** "About these numbers" (transparency.showAboutScreen), faded in over the final result. */
  about: number;
}

/** Layer opacities for an edit state: Live fades out as a close-up starts slowing, back in on resume; the final
 * screen fades in after the CUTAWAY hold; the optional about screen fades in over it. */
export function layersAt(a: Analysis, st: EditState): Layers {
  return { ...baseLayers(a, st), about: st.mode === "ABOUT" ? easeInOut(st.u / Math.max(1e-6, a.timing.crossfadeS)) : 0 };
}

function baseLayers(a: Analysis, st: EditState): Omit<Layers, "about"> {
  const cf = Math.max(1e-6, a.timing.crossfadeS);
  switch (st.mode) {
    case "LIVE":
      return { live: 1, closeUp: 0, final: 0 };
    case "SLOWING": {
      const x = easeInOut(st.u / cf);
      return { live: 1 - x, closeUp: x, final: 0 };
    }
    case "FREEZE":
      return { live: 0, closeUp: 1, final: 0 };
    case "RESUME": {
      const x = easeInOut(st.p);
      return { live: x, closeUp: 1 - x, final: 0 };
    }
    case "FINAL":
      return { live: 1, closeUp: 0, final: easeInOut((st.u - cf) / cf) };
    case "ABOUT":
      return { live: 1, closeUp: 0, final: 1 };
  }
}

/** Source time the stage shows (the held last frame in FINAL sits one frame before the end). */
export function stageTime(a: Analysis, st: EditState): number {
  return Math.max(0, Math.min(a.source.durationS - 1 / a.source.fps, st.sourceTime));
}

const layer = (opacity: number): CSSProperties => ({ position: "absolute", inset: 0, opacity });

export function Player({ analysis: a, tracks, outputTime, media, width = L.W, overlays = ALL_OVERLAYS }: PlayerProps):
  ReactNode {
  // Derived once per analysis (pure memoisation, not animation state).
  const lines = useMemo(() => subtitleLines(a.words), [a]);
  const bars = useMemo(() => levelBars(a, 600), [a]);
  const segs = useMemo(() => buildEditList(a), [a]);
  const st = stateAt(a, segs, outputTime);
  const op = layersAt(a, st);
  const t = stageTime(a, st);
  const scale = width / L.W;
  const slow = slowFrameAt(st);
  const still = st.mode === "FREEZE" ? st.closeUp?.freezeImage : slow?.still;
  return (
    <div data-mode={st.mode} style={{ width, height: L.H * scale, overflow: "hidden", position: "relative",
      background: T.bg }}>
      <div style={{ width: L.W, height: L.H, transform: `scale(${scale})`, transformOrigin: "0 0", position: "absolute",
        left: 0, top: 0, fontFamily: T.sans, color: T.text, background: T.bg }}>
        <StageVideo t={t} media={media} view={stageView(a, st)} still={still} detail={slow?.detail} />
        {op.live > 0 && op.final < 1 && (
          <div data-layer="live" style={layer(op.live)}>
            <LiveScreen analysis={a} tracks={tracks} t={t} media={media} overlays={overlays} lines={lines}
              bars={bars} activeCloseUp={st.closeUp?.index ?? null}
              forceBadge={st.mode === "FINAL" ? "cutaway" : undefined} />
          </div>
        )}
        {op.closeUp > 0 && st.closeUp && (
          <div data-layer="closeup" style={layer(op.closeUp)}>
            <CloseUpScreen a={a} tracks={tracks} st={st} media={media} bars={bars} />
          </div>
        )}
        <SourceCredit text={a.source.credit} opacity={1 - op.final} />
        {op.final > 0 && op.about < 1 && (
          <div data-layer="final" style={layer(op.final)}>
            <FinalScreen a={a} media={media} />
          </div>
        )}
        {op.about > 0 && (
          <div data-layer="about" style={{ ...layer(op.about), background: T.bg }}>
            <Header question={a.question} right={<TruthPill />} />
            <AboutBody a={a} x={L.pad} y={L.header + L.pad} w={L.W - 2 * L.pad} h={L.H - L.header - 2 * L.pad}
              cols={3} fs={26} />
          </div>
        )}
      </div>
    </div>
  );
}

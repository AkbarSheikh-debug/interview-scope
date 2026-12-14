// The 9:16 export layout: 1080×1920 for Shorts and Reels. The video sits on top, cropped
// to a square around the guest's face; the event card and the voice pitch panel stack below; the face tracking
// tiles are dropped. Close-ups and the final result use the same components as 16:9 at this geometry. Every text
// stays `V.safe` px inside the frame edges. Pure: (analysis, tracks, outputTime) -> elements, like Player.
import { type ReactNode, useMemo } from "react";
import type { Tracks } from "../lib/tracks";
import type { Analysis } from "../types/analysis";
import { AboutBody } from "./About";
import { CloseUpCard, CloseUpProgress, CloseUpStage, stageView } from "./CloseUp";
import { COPY } from "./copy";
import { lineAt, subtitleLines } from "./derive";
import { buildEditList, slowFrameAt, stateAt } from "./editlist";
import { fmtMinSec, portraitView, windowBars } from "./Final";
import { ALL_OVERLAYS, EventCardView, Logo, type Overlays, PitchPanel, type Rect, SourceCredit, StageOverlay, StageVideo,
  TruthPill } from "./Live";
import type { Box, MediaSlots } from "./media";
import { layersAt, stageTime } from "./Player";
import { T, monoLabel } from "./theme";
import { V } from "./layout";

export { V };

/** Square source view around the guest's median face centre (stable for the whole clip: no reframing jitter). */
export function guestSquare(a: Analysis, tracks: Tracks): Box {
  const W = a.source.width;
  const H = a.source.height;
  const side = Math.min(W, H);
  const xs: number[] = [];
  const ys: number[] = [];
  if (tracks.has("face_x")) {
    for (let f = 0; f < tracks.numFrames; f += 5) {
      const x = tracks.value("face_x", f) + tracks.value("face_w", f) / 2;
      const y = tracks.value("face_y", f) + tracks.value("face_h", f) / 2;
      if (!Number.isNaN(x) && !Number.isNaN(y)) {
        xs.push(x);
        ys.push(y);
      }
    }
  }
  const med = (v: number[], d: number): number => (v.length ? [...v].sort((p, q) => p - q)[v.length >> 1]! : d);
  const cx = med(xs, W / 2);
  const cy = med(ys, H / 2);
  return [Math.max(0, Math.min(W - side, cx - side / 2)), Math.max(0, Math.min(H - side, cy - side / 2)), side, side];
}

function VHeader({ question, right }: { question: string; right: ReactNode }): ReactNode {
  return (
    <div style={{ position: "absolute", left: 0, top: 0, width: V.W, height: V.header, background: T.bg,
      borderBottom: `1px solid ${T.panelEdge}` }}>
      <div style={{ position: "absolute", left: V.safe, right: V.safe, top: 64, display: "flex", alignItems: "center",
        gap: 16 }}>
        <Logo />
        <div style={{ fontWeight: 700, fontSize: 28, color: T.text, whiteSpace: "nowrap", flex: 1 }}>{COPY.appName}</div>
        {right}
      </div>
      <div style={{ position: "absolute", left: V.safe, right: V.safe, top: 124, fontSize: 24, color: T.textMuted,
        lineHeight: 1.3, overflow: "hidden", display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical" }}>
        {question}
      </div>
    </div>
  );
}

function VFinal({ a, media }: { a: Analysis; media: MediaSlots }): ReactNode {
  const f = a.final;
  const p = a.guest.pronoun;
  const box = { x: V.safe, y: V.stage.y, w: V.W - 2 * V.safe, h: V.H - V.stage.y - V.safe };
  const stillH = 520;
  const bars = windowBars(a, Math.max(0, f.pullQuote.atS - 0.5), Math.min(a.source.durationS, f.pullQuote.atS + 3), 40);
  return (
    <div style={{ position: "absolute", inset: 0, background: T.bg }}>
      <VHeader question={a.question} right={<TruthPill />} />
      <div style={{ position: "absolute", left: box.x, top: box.y, width: box.w, height: box.h }}>
        <div style={{ position: "relative", width: box.w, height: stillH, borderRadius: 10, overflow: "hidden",
          background: "#000" }}>
          {f.pullQuote.image && <media.Video t={f.pullQuote.atS} view={portraitView(a, box.w / stillH)} width={box.w}
            height={stillH} still={f.pullQuote.image} />}
          <div data-k="answer-tag" style={{ position: "absolute", left: 20, top: 20, ...monoLabel, color: T.text,
            fontSize: 18, background: "rgba(16,27,31,0.85)", borderRadius: 6, padding: "6px 12px" }}>
            {`${COPY.answerAt} ${fmtMinSec(f.pullQuote.atS)}`}
          </div>
        </div>
        <div style={{ ...monoLabel, marginTop: 28, fontSize: 18 }}>{COPY.inWords(p)}</div>
        <div data-k="pull-quote" style={{ fontSize: 40, fontWeight: 600, color: T.text, marginTop: 10, lineHeight: 1.25 }}>
          {`“${f.pullQuote.text}”`}
        </div>
        <svg width={box.w} height={44} style={{ marginTop: 18 }}>
          {bars.map((v, i) => {
            const bw = box.w / bars.length;
            const hgt = Math.max(2, v * 40);
            return <rect key={i} x={i * bw} y={22 - hgt / 2} width={Math.max(1, bw - 4)} height={hgt} rx={1.5}
              fill={T.accent} opacity={0.85} />;
          })}
        </svg>
        <div style={{ height: 1, background: T.panelEdge, margin: "28px 0" }} />
        <div style={{ ...monoLabel, fontSize: 18 }}>{COPY.finalResult}</div>
        <div style={{ fontSize: 40, color: T.text, marginTop: 18 }}>{COPY.didLie(p)}</div>
        <div data-k="verdict" style={{ fontSize: 88, fontWeight: 800, color: T.alert, lineHeight: 1.05 }}>
          {f.lieVerdict}
        </div>
        <div style={{ fontSize: 26, color: T.textMuted, marginTop: 10, lineHeight: 1.3 }}>{COPY.lieExplanation(p)}</div>
        <div style={{ fontSize: 36, color: T.text, marginTop: 34 }}>{f.stanceQuestion}</div>
        <div data-k="stance" style={{ fontSize: 60, fontWeight: 800, color: T.accent, lineHeight: 1.1, marginTop: 4 }}>
          {f.stanceAnswer}
        </div>
        <div style={{ fontSize: 24, color: T.textMuted, marginTop: 10, lineHeight: 1.3 }}>{f.stanceSummary}</div>
      </div>
    </div>
  );
}

export interface VerticalProps {
  analysis: Analysis;
  tracks: Tracks;
  outputTime: number;
  media: MediaSlots;
  overlays?: Overlays;
}

const layer = (opacity: number) => ({ position: "absolute", inset: 0, opacity }) as const;

/** The 1080×1920 frame at one output time (no scaling: hosts render it at its design size). */
export function VerticalPlayer({ analysis: a, tracks, outputTime, media, overlays = ALL_OVERLAYS }: VerticalProps):
  ReactNode {
  const lines = useMemo(() => subtitleLines(a.words, 34), [a]);
  const segs = useMemo(() => buildEditList(a), [a]);
  const square = useMemo(() => guestSquare(a, tracks), [a, tracks]);
  const st = stateAt(a, segs, outputTime);
  const op = layersAt(a, st);
  const t = stageTime(a, st);
  const slow = slowFrameAt(st);
  const still = st.mode === "FREEZE" ? st.closeUp?.freezeImage : slow?.still;
  return (
    <div data-mode={st.mode} style={{ width: V.W, height: V.H, position: "relative", overflow: "hidden",
      background: T.bg, fontFamily: T.sans, color: T.text }}>
      <StageVideo t={t} media={media} view={stageView(a, st, square)} still={still} detail={slow?.detail}
        stage={V.stage} />
      {op.live > 0 && op.final < 1 && (
        <div data-layer="live" style={layer(op.live)}>
          <VHeader question={a.question} right={<TruthPill />} />
          <StageOverlay analysis={a} tracks={tracks} t={t} overlays={overlays} line={lineAt(lines, t)}
            forceBadge={st.mode === "FINAL" ? "cutaway" : undefined} stage={V.stage} view={square} />
          {overlays.cards && <EventCardView a={a} t={t} box={V.card} />}
          <PitchPanel a={a} tracks={tracks} t={t} box={V.pitch} />
        </div>
      )}
      {op.closeUp > 0 && st.closeUp && (
        <div data-layer="closeup" style={layer(op.closeUp)}>
          <VHeader question={a.question} right={<CloseUpProgress index={st.closeUp.index} count={a.closeUps.length} />} />
          <CloseUpStage a={a} st={st} media={media} stage={V.stage} full={square} />
          <CloseUpCard a={a} tracks={tracks} st={st} box={V.closeUpCard} chartH={90} />
        </div>
      )}
      <SourceCredit text={a.source.credit} stage={V.stage} opacity={1 - op.final} />
      {op.final > 0 && op.about < 1 && (
        <div data-layer="final" style={layer(op.final)}>
          <VFinal a={a} media={media} />
        </div>
      )}
      {op.about > 0 && (
        <div data-layer="about" style={{ ...layer(op.about), background: T.bg }}>
          <VHeader question={a.question} right={<TruthPill />} />
          <AboutBody a={a} x={V.safe} y={V.stage.y} w={V.W - 2 * V.safe} h={V.H - V.stage.y - V.safe} cols={1}
            fs={24} />
        </div>
      )}
    </div>
  );
}

// Screen 1 (live playback): header, video stage with badge, face overlay and subtitles, event card,
// voice pitch panel, face tracking panel and timeline strip. Pure: (analysis, tracks, t) -> elements.
import type { CSSProperties, ReactNode } from "react";
import type { Tracks } from "../lib/tracks";
import type { Analysis } from "../types/analysis";
import { CATEGORY_LABEL, COPY } from "./copy";
import {
  type Badge,
  type FaceGeom,
  badgeAt,
  citedStats,
  dialRange,
  eventAt,
  faceAt,
  fmtSigned,
  fmtTime,
  levelBars,
  lineAt,
  pitchAt,
  type SubtitleLine,
  uncertaintyAt,
} from "./derive";
import type { Box, MediaSlots } from "./media";
import { type Rect, STAGE } from "./layout";
import { L, T, monoLabel } from "./theme";

export interface Overlays {
  face: boolean;
  subtitles: boolean;
  cards: boolean;
}

export type { Badge };
export const ALL_OVERLAYS: Overlays = { face: true, subtitles: true, cards: true };

const abs = (x: number, y: number, w: number, h: number): CSSProperties => ({
  position: "absolute",
  left: x,
  top: y,
  width: w,
  height: h,
});

// ------------------------------------------------------------------------------------------ header

export function Logo(): ReactNode {
  const bars = [10, 22, 14, 30, 18, 26, 12];
  return (
    <svg width={44} height={32} viewBox="0 0 44 32" aria-hidden>
      {bars.map((h, i) => (
        <rect key={i} x={i * 6 + 1} y={16 - h / 2} width={3} height={h} rx={1.5} fill={T.accent} />
      ))}
    </svg>
  );
}

export function Header({ question, right }: { question: string; right: ReactNode }): ReactNode {
  return (
    <div style={{ ...abs(0, 0, L.W, L.header), display: "flex", alignItems: "center", padding: `0 ${L.pad}px`,
      boxSizing: "border-box", borderBottom: `1px solid ${T.panelEdge}`, gap: 18, background: T.bg }}>
      <Logo />
      <div style={{ fontWeight: 700, fontSize: 24, color: T.text, whiteSpace: "nowrap" }}>{COPY.appName}</div>
      <div style={{ color: T.textMuted, fontSize: 22, overflow: "hidden", textOverflow: "ellipsis",
        whiteSpace: "nowrap", flex: 1, marginLeft: 12 }}>{question}</div>
      {right}
    </div>
  );
}

export function TruthPill(): ReactNode {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 14, border: `1px solid ${T.panelEdge}`,
      borderRadius: 22, padding: "8px 18px", background: T.panel }}>
      <span style={{ ...monoLabel, color: T.textMuted, fontSize: 14 }}>{COPY.truthLabel}</span>
      <span style={{ color: T.alert, fontSize: 20, fontWeight: 600 }}>● {COPY.verdict}</span>
    </div>
  );
}

// ------------------------------------------------------------------------------------------ video stage

const BADGE_TEXT: Record<Exclude<Badge, null>, string> = {
  guest: COPY.badge.guest,
  pause: COPY.badge.pause,
  cutaway: COPY.badge.cutaway,
};

/** Optional source credit under the stage, right-aligned.
 * Shown while there is video on screen; it fades out with the final screen's fade-in. */
export function SourceCredit({ text, stage = STAGE, opacity }: { text: string | undefined; stage?: Rect;
  opacity: number }): ReactNode {
  if (!text || opacity <= 0) return null;
  return (
    <div data-k="credit" style={{ position: "absolute", left: stage.x, top: stage.y + stage.h + 5, width: stage.w,
      textAlign: "right", fontFamily: T.sans, fontSize: 13, lineHeight: "16px", color: T.textMuted, opacity,
      whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
      {text}
    </div>
  );
}

export function StateBadge({ text, color = T.accent }: { text: string; color?: string }): ReactNode {
  return (
    <div data-k="badge" style={{ position: "absolute", left: 20, top: 20, ...monoLabel, color, fontSize: 16,
      background: "rgba(16,27,31,0.85)", border: `1px solid ${color}`, borderRadius: 6, padding: "6px 12px" }}>
      {text}
    </div>
  );
}

function Brackets({ x, y, w, h }: { x: number; y: number; w: number; h: number }): ReactNode {
  const k = Math.min(w, h) * 0.18;
  const c = T.track;
  const path = [
    `M${x},${y + k}V${y}H${x + k}`,
    `M${x + w - k},${y}H${x + w}V${y + k}`,
    `M${x + w},${y + h - k}V${y + h}H${x + w - k}`,
    `M${x + k},${y + h}H${x}V${y + h - k}`,
  ].join(" ");
  return <path d={path} stroke={c} strokeWidth={3} fill="none" />;
}

function Callout({ from, to, text }: { from: [number, number]; to: [number, number]; text: string }): ReactNode {
  return (
    <g>
      <circle cx={from[0]} cy={from[1]} r={4} fill={T.track} />
      <polyline points={`${from[0]},${from[1]} ${to[0]},${from[1] + (to[1] - from[1]) * 0.15} ${to[0]},${to[1]}`}
        stroke={T.track} strokeWidth={1.5} fill="none" />
      <rect x={to[0] - 4} y={to[1] - 30} width={text.length * 12 + 18} height={30} rx={4} fill="rgba(16,27,31,0.88)"
        stroke={T.track} />
      <text x={to[0] + 6} y={to[1] - 9} fill={T.text} fontFamily={T.mono} fontSize={18}>{text}</text>
    </g>
  );
}

export function FaceOverlay({ face, scale, view }: { face: FaceGeom; scale: number; view: Box }): ReactNode {
  if (!face.visible) return null;
  const sx = (x: number): number => (x - view[0]) * scale;
  const sy = (y: number): number => (y - view[1]) * scale;
  const [x, y, w, h] = face.box;
  const eyeMid: [number, number] = [sx((face.eyeL[0] + face.eyeR[0]) / 2), sy((face.eyeL[1] + face.eyeR[1]) / 2)];
  const mouth: [number, number] = [sx(face.mouth[0]), sy(face.mouth[1])];
  const right = sx(x + w) + 40;
  return (
    <svg style={{ position: "absolute", inset: 0, overflow: "visible" }} width="100%" height="100%">
      <Brackets x={sx(x)} y={sy(y)} w={w * scale} h={h * scale} />
      <Callout from={eyeMid} to={[right, sy(y) + h * scale * 0.2]} text={`${fmtSigned(face.tiltDeg)}°`} />
      <Callout from={mouth} to={[right, sy(y) + h * scale * 0.85]} text={COPY.mouth} />
    </svg>
  );
}

export function Subtitles({ line, t }: { line: SubtitleLine | null; t: number }): ReactNode {
  if (!line) return null;
  return (
    <div style={{ position: "absolute", left: 40, right: 40, bottom: 28, textAlign: "center", fontSize: 30,
      lineHeight: 1.3, color: T.text, textShadow: "0 2px 6px rgba(0,0,0,0.9), 0 0 2px #000" }}>
      {line.words.map((w, i) => (
        <span key={i} style={{ opacity: w.startS <= t + 0.02 ? 1 : 0.55 }}>{`${w.text} `}</span>
      ))}
    </div>
  );
}

export { type Rect, STAGE };

/** The stage's video, drawn once under every layer (one real <video> in the web host). */
export function StageVideo({ t, media, view, still, detail, stage = STAGE }: { t: number; media: MediaSlots;
  view: Box; still?: string | undefined; detail?: { still: string; box: Box } | undefined; stage?: Rect }):
  ReactNode {
  return (
    <div style={{ ...abs(stage.x, stage.y, stage.w, stage.h), overflow: "hidden", borderRadius: 10,
      background: "#000" }}>
      <media.Video t={t} view={view} width={stage.w} height={stage.h} main />
      {still && <div style={{ position: "absolute", inset: 0 }}>
        <media.Video t={t} view={view} width={stage.w} height={stage.h} still={still} />
      </div>}
      {detail && <div style={{ position: "absolute", inset: 0 }}>
        <media.Video t={t} view={view} width={stage.w} height={stage.h} still={detail.still} stillBox={detail.box} />
      </div>}
    </div>
  );
}

/** Live overlays on the stage: badge, face brackets and callouts, subtitles (the video is drawn underneath). */
export function StageOverlay(props: {
  analysis: Analysis;
  tracks: Tracks;
  t: number;
  overlays: Overlays;
  line: SubtitleLine | null;
  forceBadge?: Badge | undefined;
  stage?: Rect;
  view?: Box;
}): ReactNode {
  const { analysis: a, tracks, t, overlays, line, forceBadge, stage = STAGE } = props;
  const view: Box = props.view ?? [0, 0, a.source.width, a.source.height];
  const scale = stage.w / view[2];
  const badge = forceBadge ?? badgeAt(a, tracks, t);
  const face = faceAt(a, tracks, t);
  return (
    <div style={{ ...abs(stage.x, stage.y, stage.w, stage.h), overflow: "hidden", borderRadius: 10 }}>
      {overlays.face && badge !== "cutaway" && <FaceOverlay face={face} scale={scale} view={view} />}
      {badge && <StateBadge text={BADGE_TEXT[badge]} color={badge === "pause" ? T.alert : T.accent} />}
      {overlays.subtitles && badge !== "cutaway" && <Subtitles line={line} t={t} />}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ right column

const panel = (r: Rect): CSSProperties => ({
  ...abs(r.x, r.y, r.w, r.h),
  background: T.panel,
  border: `1px solid ${T.panelEdge}`,
  borderRadius: 10,
  boxSizing: "border-box",
  padding: 22,
});

export const COL = { cardY: L.header + L.pad, cardH: 230, pitchH: 300, faceH: 0 } as const;
const CARD_BOX: Rect = { x: L.colX, y: COL.cardY, w: L.colW, h: COL.cardH };
const PITCH_BOX: Rect = { x: L.colX, y: COL.cardY + COL.cardH + L.pad, w: L.colW, h: COL.pitchH };

/** "1 of 25 · 9.8/min · " ahead of a card's time (transparency.showBaseRates), else nothing. */
export function rateLabel(a: Analysis, ids: string[]): ReactNode {
  if (!a.transparency?.showBaseRates) return null;
  const e = citedStats(a, ids);
  if (!e?.stats) return null;
  return <span data-k="base-rate" style={{ color: T.track }}>{`${COPY.baseRate(e.stats.kindCount, e.stats.kindPerMin)} · `}</span>;
}

export function EventCardView({ a, t, box = CARD_BOX }: { a: Analysis; t: number; box?: Rect }): ReactNode {
  const ev = eventAt(a, t);
  return (
    <div style={panel(box)}>
      {ev ? (
        <>
          <div style={{ display: "flex", justifyContent: "space-between" }}>
            <span style={monoLabel}>{CATEGORY_LABEL[ev.card.category] ?? ev.card.category}</span>
            <span style={{ ...monoLabel, color: T.textMuted }}>
              {rateLabel(a, ev.card.evidenceIds)}{fmtTime(ev.card.atS)}
            </span>
          </div>
          <div data-k="event-title" style={{ fontSize: 32, fontWeight: 700, color: T.text, marginTop: 16,
            lineHeight: 1.15 }}>
            {ev.card.title}
          </div>
          <div style={{ fontSize: 21, color: T.textMuted, marginTop: 12, lineHeight: 1.35 }}>{ev.card.body}</div>
        </>
      ) : null}
    </div>
  );
}

function polar(cx: number, cy: number, r: number, frac: number): [number, number] {
  const ang = Math.PI * (1 - frac); // 0 -> left, 1 -> right
  return [cx + r * Math.cos(ang), cy - r * Math.sin(ang)];
}

export function PitchPanel({ a, tracks, t, box = PITCH_BOX }: { a: Analysis; tracks: Tracks; t: number;
  box?: Rect }): ReactNode {
  const p = pitchAt(a, tracks, t);
  const unc = uncertaintyAt(a, tracks, t);
  const [lo, hi] = dialRange(a.guest.pitchBaselineHz);
  const frac = (hz: number): number => Math.max(0, Math.min(1, (hz - lo) / (hi - lo)));
  const cx = 150;
  const cy = 170;
  const r = 120;
  const ticks = [];
  for (let hz = lo; hz <= hi + 1e-6; hz += 10) {
    const major = hz % 50 === 0;
    const [x1, y1] = polar(cx, cy, r, frac(hz));
    const [x2, y2] = polar(cx, cy, r - (major ? 16 : 8), frac(hz));
    ticks.push(<line key={hz} x1={x1} y1={y1} x2={x2} y2={y2} stroke={major ? T.text : T.textMuted}
      strokeWidth={major ? 2 : 1} />);
    if (major) {
      const [tx, ty] = polar(cx, cy, r + 18, frac(hz));
      ticks.push(<text key={`l${hz}`} x={tx} y={ty} fill={T.textMuted} fontSize={13} fontFamily={T.mono}
        textAnchor="middle">{hz}</text>);
    }
  }
  const med = polar(cx, cy, r + 4, frac(a.guest.pitchBaselineHz));
  const needle = p.active && p.hz !== null && p.needleHz !== null ? polar(cx, cy, r - 22, frac(p.needleHz)) : null;
  const level = Math.max(0, Math.min(1, (p.levelDbfs + 60) / 60));
  return (
    <div style={panel(box)}>
      <div style={monoLabel}>{COPY.pitchPanel}</div>
      <svg width={300} height={200} style={{ position: "absolute", left: 10, top: 56 }}>
        <path d={`M${cx - r},${cy} A${r},${r} 0 0 1 ${cx + r},${cy}`} stroke={T.panelEdge} strokeWidth={6}
          fill="none" />
        {ticks}
        <circle cx={med[0]} cy={med[1]} r={5} fill={T.accent} />
        {needle && <line x1={cx} y1={cy} x2={needle[0]} y2={needle[1]} stroke={T.alert} strokeWidth={4}
          strokeLinecap="round" />}
        <circle cx={cx} cy={cy} r={7} fill={T.text} />
      </svg>
      <div style={{ position: "absolute", left: 330, top: 70, right: 20 }}>
        {!p.active ? (
          <div data-k="pitch-hz" style={{ fontSize: 26, color: T.textMuted }}>{COPY.noTurn}</div>
        ) : (
          <>
            <div data-k="pitch-hz" style={{ fontSize: 56, fontWeight: 700, color: T.text,
              fontVariantNumeric: "tabular-nums" }}>
              {p.hz === null ? COPY.unvoiced : `${Math.round(p.hz)} Hz`}
              {p.hz !== null && unc?.pitchHz != null && (
                <span data-k="pitch-unc" style={{ fontSize: 24, fontWeight: 400, color: T.textMuted, marginLeft: 10 }}>
                  {COPY.plusMinus(Math.max(1, Math.round(unc.pitchHz)), 0, "")}
                </span>
              )}
            </div>
            <div style={{ fontSize: 20, color: p.pct !== null && p.pct > 0 ? T.accent : T.textMuted, marginTop: 6 }}>
              {p.pct === null || p.hz === null ? "\u00a0"
                : `${fmtSigned(p.pct)}% ${COPY.vs} ${Math.round(a.guest.pitchBaselineHz)} Hz ${COPY.pitchMedian}`}
            </div>
          </>
        )}
      </div>
      <div style={{ position: "absolute", left: 22, right: 22, bottom: 20 }}>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 17, color: T.textMuted }}>
          <span>{COPY.level}</span>
          <span style={{ fontFamily: T.mono }}>{`${fmtSigned(p.levelDbfs)} dBFS`}</span>
        </div>
        <div style={{ height: 10, background: T.panelEdge, borderRadius: 5, marginTop: 8, overflow: "hidden" }}>
          <div style={{ width: `${level * 100}%`, height: "100%", background: T.accent }} />
        </div>
      </div>
    </div>
  );
}

/** A tile box of the given aspect centred on (cx, cy), `width` source px wide, kept inside the frame. */
export function tileBox(cx: number, cy: number, width: number, aspect: number, W: number, H: number): Box {
  const w = Math.min(W, Math.max(8, width));
  const h = w / aspect;
  const x = Math.max(0, Math.min(W - w, cx - w / 2));
  const y = Math.max(0, Math.min(H - h, cy - h / 2));
  return [x, y, w, h];
}

export function FacePanel(props: { a: Analysis; tracks: Tracks; t: number; media: MediaSlots }): ReactNode {
  const { a, tracks, t, media } = props;
  const y = COL.cardY + COL.cardH + L.pad + COL.pitchH + L.pad;
  const h = L.H - L.timeline - L.pad - y;
  const face = faceAt(a, tracks, t);
  const unc = uncertaintyAt(a, tracks, t);
  const pm = (v: number | null | undefined, digits: number): string =>
    v == null ? "" : ` ${COPY.plusMinus(v, digits, "")}`;
  const tileW = Math.floor((L.colW - 44 - 16) / 2);
  const tileH = Math.round(tileW * 0.56);
  const aspect = tileW / tileH;
  const W = a.source.width;
  const H = a.source.height;
  const eyes = face.visible ? tileBox((face.eyeL[0] + face.eyeR[0]) / 2, (face.eyeL[1] + face.eyeR[1]) / 2,
    face.iod * 2.4, aspect, W, H) : null;
  const mouth = face.visible ? tileBox(face.mouth[0], face.mouth[1], face.iod * 1.9, aspect, W, H) : null;
  const tile = (box: Box | null, label: string, value: string, x: number): ReactNode => (
    <div style={{ position: "absolute", left: x, top: 56, width: tileW }}>
      <div style={{ width: tileW, height: tileH, borderRadius: 8, overflow: "hidden", background: "#000",
        position: "relative", border: `1px solid ${T.panelEdge}` }}>
        {box ? <media.Video t={t} view={box} width={tileW} height={tileH} />
          : <div style={{ color: T.textMuted, fontSize: 15, padding: 12 }}>{COPY.noLandmarks}</div>}
        <div style={{ position: "absolute", left: 8, bottom: 6, ...monoLabel, fontSize: 11, color: T.track }}>
          {COPY.opticalFlow}
        </div>
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 10, fontSize: 19 }}>
        <span style={{ color: T.textMuted }}>{label}</span>
        <span data-k={label} style={{ color: T.text, fontFamily: T.mono }}>{value}</span>
      </div>
    </div>
  );
  return (
    <div style={panel({ x: L.colX, y, w: L.colW, h })}>
      <div style={monoLabel}>{COPY.facePanel}</div>
      {tile(eyes, COPY.lensTilt, face.visible ? `${fmtSigned(face.tiltDeg)}°${pm(unc?.tiltDeg, 1)}` : "–", 22)}
      {tile(mouth, COPY.mouthMotion, face.visible && !Number.isNaN(face.mouthPxFr)
        ? `${face.mouthPxFr.toFixed(1)}${pm(unc?.mouthPxFr, 1)} px/fr` : "–", 22 + tileW + 16)}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ timeline

export function TimelineStrip(props: {
  a: Analysis;
  t: number;
  bars: number[];
  activeCloseUp: number | null;
  quietRule: { belowDbfs: number; minS: number } | null;
}): ReactNode {
  const { a, t, bars, activeCloseUp, quietRule } = props;
  const dur = a.source.durationS;
  const x0 = L.pad + 160;
  const w = L.W - x0 - L.pad - 360;
  const top = L.H - L.timeline;
  const waveH = 56;
  const px = (s: number): number => x0 + (s / dur) * w;
  const bw = w / bars.length;
  return (
    <div style={{ ...abs(0, top, L.W, L.timeline), borderTop: `1px solid ${T.panelEdge}`, background: T.bg }}>
      <div style={{ position: "absolute", left: L.pad, top: 26, ...monoLabel, fontSize: 13, color: T.textMuted }}>
        {COPY.timeline}
      </div>
      <svg width={L.W} height={L.timeline} style={{ position: "absolute", left: 0, top: 0 }}>
        {a.quietIntervals.map((q, i) => (
          <rect key={i} x={px(q.startS)} y={14} width={Math.max(1, px(q.endS) - px(q.startS))} height={waveH}
            fill="rgba(140,150,158,0.16)" />
        ))}
        {bars.map((v, i) => {
          const hgt = Math.max(1, v * waveH);
          return <rect key={i} x={x0 + i * bw} y={14 + (waveH - hgt) / 2} width={Math.max(1, bw - 1)} height={hgt}
            fill={x0 + i * bw <= px(t) ? T.accent : T.textMuted} opacity={0.85} />;
        })}
        {a.closeUps.map((c) => (
          <g key={c.index}>
            <rect x={px(c.atS) - 7} y={80} width={14} height={14} rx={3}
              fill={activeCloseUp === c.index ? T.alert : "none"} stroke={activeCloseUp === c.index ? T.alert : T.accent}
              strokeWidth={2} />
          </g>
        ))}
        <line x1={px(t)} x2={px(t)} y1={8} y2={100} stroke={T.text} strokeWidth={2} />
      </svg>
      <div style={{ position: "absolute", left: L.pad, top: 80, ...monoLabel, fontSize: 12 }}>{COPY.closeUps}</div>
      <div data-k="time" style={{ position: "absolute", right: L.pad, top: 22, fontFamily: T.mono, fontSize: 22,
        color: T.text }}>
        {fmtTime(t)} <span style={{ color: T.textMuted }}>/ {fmtTime(dur)}</span>
      </div>
      {quietRule && (
        <div style={{ position: "absolute", right: L.pad, top: 66, fontSize: 14, color: T.textMuted }}>
          {COPY.quietRule(quietRule.belowDbfs, quietRule.minS)}
        </div>
      )}
    </div>
  );
}

export interface LiveProps {
  analysis: Analysis;
  tracks: Tracks;
  t: number;
  media: MediaSlots;
  overlays: Overlays;
  lines: SubtitleLine[];
  bars: number[];
  activeCloseUp: number | null;
  forceBadge?: Badge | undefined;
}

/** Screen 1 without the stage video (the player draws that once, under every layer). */
export function LiveScreen(props: LiveProps): ReactNode {
  const { analysis: a, tracks, t, media, overlays, lines, bars, activeCloseUp, forceBadge } = props;
  return (
    <>
      <Header question={a.question} right={<TruthPill />} />
      <StageOverlay analysis={a} tracks={tracks} t={t} overlays={overlays} line={lineAt(lines, t)}
        forceBadge={forceBadge} />
      {overlays.cards && <EventCardView a={a} t={t} />}
      <PitchPanel a={a} tracks={tracks} t={t} />
      <FacePanel a={a} tracks={tracks} t={t} media={media} />
      <TimelineStrip a={a} t={t} bars={bars} activeCloseUp={activeCloseUp} quietRule={a.audio.quietRule} />
    </>
  );
}

export { levelBars };

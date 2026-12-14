// Screen 2 (close-up): progress header, zoomed stage with SLOW / FREEZE FRAME and crop badges, landmark overlay
// drawing on after the freeze, caption, wider view, and the close-up card with its mini chart and countdown.
// Pure: every animation is a function of the edit state (mode, progress p, seconds u into the segment).
import type { ReactNode } from "react";
import type { Tracks } from "../lib/tracks";
import type { Analysis, CloseUp } from "../types/analysis";
import { COPY } from "./copy";
import { citedStats, fmtTime, sample } from "./derive";
import { easeInOut, type EditState, slowFrameAt } from "./editlist";
import { Header, type Rect, rateLabel, STAGE, StateBadge, TimelineStrip } from "./Live";
import type { Box, MediaSlots } from "./media";
import { L, T, monoLabel } from "./theme";

const lerp = (a: number, b: number, x: number): number => a + (b - a) * x;

/** A box of the given aspect with the same centre and height as `b` (narrower if it would leave the frame),
 * kept inside the frame. */
export function fitAspect(b: Box, aspect: number, W: number, H: number): Box {
  let h = b[3];
  let w = h * aspect;
  if (w > W) {
    w = W;
    h = w / aspect;
  }
  if (h > H) {
    h = H;
    w = h * aspect;
  }
  const cx = b[0] + b[2] / 2;
  const cy = b[1] + b[3] / 2;
  return [Math.max(0, Math.min(W - w, cx - w / 2)), Math.max(0, Math.min(H - h, cy - h / 2)), w, h];
}

/** The close-up's crop at another aspect: same centre and height, widened (zooming out) until every overlay
 * vertex fits with a 10% margin. */
export function refit(a: Analysis, c: CloseUp, aspect: number): Box {
  const pts = c.overlay.polylines.flat();
  const b = c.cropBox as Box;
  let h = b[3];
  if (pts.length) {
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    const spanW = (Math.max(...xs) - Math.min(...xs)) * 1.2;
    const spanH = (Math.max(...ys) - Math.min(...ys)) * 1.2;
    h = Math.max(h, spanW / aspect, spanH);
    const cx = (Math.max(...xs) + Math.min(...xs)) / 2;
    const cy = (Math.max(...ys) + Math.min(...ys)) / 2;
    return fitAspect([cx - (h * aspect) / 2, cy - h / 2, h * aspect, h], aspect, a.source.width, a.source.height);
  }
  return fitAspect([b[0] + b[2] / 2 - (h * aspect) / 2, b[1], h * aspect, h], aspect, a.source.width, a.source.height);
}

/** The source-pixel view of the stage at this edit state: `full` (the whole frame by default) -> the close-up's
 * crop while slowing, back on resume. A stage of another aspect (9:16 export) gets the crop at its own aspect,
 * with the same height, so the zoom is unchanged. */
export function stageView(a: Analysis, st: EditState, full: Box = [0, 0, a.source.width, a.source.height]): Box {
  const c = st.closeUp;
  if (!c) return full;
  const aspect = full[2] / full[3];
  const crop = Math.abs(aspect - c.cropBox[2] / c.cropBox[3]) < 1e-3 ? (c.cropBox as Box) : refit(a, c, aspect);
  const x = st.mode === "SLOWING" ? easeInOut(st.p) : st.mode === "RESUME" ? 1 - easeInOut(st.p) : 1;
  return [lerp(full[0], crop[0], x), lerp(full[1], crop[1], x), lerp(full[2], crop[2], x), lerp(full[3], crop[3], x)];
}

/** Source px -> stage px for a view (the same mapping the video slot uses). */
export function project(view: Box, p: [number, number], stageW: number = STAGE.w): [number, number] {
  const s = stageW / view[2];
  return [(p[0] - view[0]) * s, (p[1] - view[1]) * s];
}

function slowLabel(rate: number): string {
  return `${COPY.badge.slow} 1/${Math.round(1 / rate)}×`;
}

export function CloseUpProgress({ index, count }: { index: number; count: number }): ReactNode {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
      <span data-k="progress" style={{ ...monoLabel, color: T.text, fontSize: 16 }}>
        {COPY.closeUp} <span style={{ color: T.textMuted }}>/</span>{" "}
        {`${String(index).padStart(2, "0")} ${COPY.of} ${String(count).padStart(2, "0")}`}
      </span>
      <div style={{ display: "flex", gap: 6 }}>
        {Array.from({ length: count }, (_, i) => (
          <div key={i} style={{ width: 46, height: 6, borderRadius: 3, background: i < index ? T.accent : T.panelEdge }} />
        ))}
      </div>
    </div>
  );
}

function LandmarkOverlay({ c, view, draw, stage }: { c: CloseUp; view: Box; draw: number; stage: Rect }):
  ReactNode {
  const ov = c.overlay;
  if (ov.kind === "none" || draw <= 0) return null;
  const color = ov.kind === "creases" ? T.accent : T.track;
  return (
    <svg data-k="overlay" style={{ position: "absolute", inset: 0, overflow: "visible" }} width={stage.w}
      height={stage.h}>
      {ov.polylines.map((line, i) => {
        const pts = line.map((p) => project(view, p as [number, number], stage.w));
        const dashed = ov.kind === "lensLine" && i === 1;
        return (
          <g key={i}>
            <polyline points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke={dashed ? T.textMuted : color}
              strokeWidth={dashed ? 2 : 3} pathLength={1} strokeDasharray={dashed ? undefined : `${draw} 1`}
              strokeLinecap="round" strokeLinejoin="round" opacity={dashed ? draw : 1} />
            {!dashed && ov.kind !== "lensLine" && pts.map((p, k) => (
              <circle key={k} cx={p[0]} cy={p[1]} r={4} fill={color} opacity={k / Math.max(1, pts.length - 1) <= draw ? 1 : 0} />
            ))}
          </g>
        );
      })}
      {ov.labels.map((lb, i) => {
        const [x, y] = project(view, lb.at as [number, number], stage.w);
        // tags sit up-right of their anchor, flipped or clamped so they never leave the stage
        const w = lb.text.length * 12 + 20;
        const lx = Math.max(16, x + 8 + w > stage.w - 16 ? x - 8 - w : x + 8);
        const ly = Math.min(stage.h - 44, Math.max(16, y - 34));
        return (
          <g key={`l${i}`} opacity={draw}>
            <rect x={lx} y={ly} width={w} height={28} rx={4} fill="rgba(16,27,31,0.88)" stroke={color} />
            <text x={lx + 10} y={ly + 20} fill={T.text} fontFamily={T.mono} fontSize={16} letterSpacing="0.1em">
              {lb.text}</text>
          </g>
        );
      })}
    </svg>
  );
}

/** Close-up overlays on the stage (the zoomed video or freeze still is drawn underneath by the player). */
export function CloseUpStage({ a, st, media, stage = STAGE, full }: { a: Analysis; st: EditState; media: MediaSlots;
  stage?: Rect; full?: Box }): ReactNode {
  const c = st.closeUp!;
  const view = stageView(a, st, full);
  const zoom = a.source.height / view[3];
  const draw = st.mode === "FREEZE" ? Math.min(1, st.u / Math.max(1e-6, a.timing.overlayDrawS)) : st.mode === "RESUME" ? 1 - st.p : 0;
  const wideW = 300;
  const wideH = Math.round((wideW * a.source.height) / a.source.width);
  return (
    <div style={{ position: "absolute", left: stage.x, top: stage.y, width: stage.w, height: stage.h, overflow: "hidden",
      borderRadius: 10 }}>
      <LandmarkOverlay c={c} view={view} draw={draw} stage={stage} />
      {st.mode === "SLOWING" && <StateBadge text={slowLabel(c.slowRate)} />}
      {slowFrameAt(st) && (
        <div data-k="interpolated" style={{ position: "absolute", left: 20, top: 66, ...monoLabel, color: T.text,
          fontSize: 13, background: "rgba(16,27,31,0.85)", border: `1px solid ${T.panelEdge}`, borderRadius: 6,
          padding: "4px 10px" }}>
          {COPY.interpolated}
        </div>
      )}
      {st.mode === "FREEZE" && <StateBadge text={COPY.badge.freeze} color={T.alert} />}
      <div data-k="crop" style={{ position: "absolute", right: 20, top: 20, ...monoLabel, color: T.text, fontSize: 16,
        background: "rgba(16,27,31,0.85)", border: `1px solid ${T.panelEdge}`, borderRadius: 6, padding: "6px 12px" }}>
        {`${zoom.toFixed(1)}× ${COPY.crop}`}
      </div>
      {st.mode === "FREEZE" && (
        <div style={{ position: "absolute", left: 20, bottom: 20, ...monoLabel, color: T.track, fontSize: 15,
          background: "rgba(16,27,31,0.85)", borderRadius: 6, padding: "6px 12px", opacity: draw }}>
          {c.caption}
        </div>
      )}
      {c.widerView && st.mode === "FREEZE" && c.freezeImage && (
        <div style={{ position: "absolute", right: 20, bottom: 20, width: wideW, background: T.panel, borderRadius: 8,
          border: `1px solid ${T.panelEdge}`, overflow: "hidden", opacity: draw }}>
          <div style={{ position: "relative", width: wideW, height: wideH }}>
            <media.Video t={c.widerView.atS} view={[0, 0, a.source.width, a.source.height]} width={wideW} height={wideH}
              still={c.freezeImage} />
          </div>
          <div style={{ padding: "8px 12px" }}>
            <div style={{ ...monoLabel, fontSize: 12 }}>{COPY.widerView}</div>
            <div style={{ color: T.text, fontSize: 18, marginTop: 4 }}>{c.widerView.label}</div>
          </div>
        </div>
      )}
    </div>
  );
}

// ------------------------------------------------------------------------------------------ card

const CHART_RANGE: Record<CloseUp["chart"]["kind"], [number, number]> = {
  audioLevel: [-60, 0],
  lensTilt: [0, 30],
  mouthMotion: [0, 5],
  auIntensity: [0, 5],
};

export function MiniChart({ a, tracks, c, t, width, height }: { a: Analysis; tracks: Tracks; c: CloseUp; t: number;
  width: number; height: number }): ReactNode {
  const [w0, w1] = c.chart.windowS;
  const [lo, hi] = CHART_RANGE[c.chart.kind];
  // lens tilt is drawn in the direction it turns at the freeze (positive = clockwise), as a 0–30° magnitude
  const tiltSign = c.chart.kind === "lensTilt"
    ? (sample(tracks, "disp_tilt_deg", c.freezeS, a.source.fps) < 0 ? -1 : 1) : 1;
  const [title, unit] = c.chart.kind === "lensTilt" && tiltSign < 0 ? COPY.chart.lensTiltCcw : COPY.chart[c.chart.kind];
  const n = 120;
  const val = (s: number): number => {
    if (c.chart.kind === "audioLevel") {
      const i = Math.round(s / a.audio.hopS);
      // smoothed: 50 ms mean around the sample
      let sum = 0;
      let k = 0;
      for (let j = i - 2; j <= i + 2; j++) {
        const v = a.audio.levelDbfs[j];
        if (v !== undefined) {
          sum += v;
          k++;
        }
      }
      return k ? sum / k : lo;
    }
    if (c.chart.kind === "lensTilt") return tiltSign * sample(tracks, "disp_tilt_deg", s, a.source.fps);
    return sample(tracks, "disp_mouth_px_fr", s, a.source.fps);
  };
  const y = (v: number): number => height - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * height;
  const x = (s: number): number => ((s - w0) / Math.max(1e-6, w1 - w0)) * width;
  const pts: string[] = [];
  for (let i = 0; i <= n; i++) {
    const s = w0 + ((w1 - w0) * i) / n;
    const v = val(s);
    if (!Number.isNaN(v)) pts.push(`${x(s).toFixed(1)},${y(v).toFixed(1)}`);
  }
  const fx = x(c.freezeS);
  const px = x(Math.max(w0, Math.min(w1, t)));
  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <span style={{ ...monoLabel, fontSize: 13 }}>{title}</span>
        <span style={{ color: T.textMuted, fontSize: 14 }}>{unit}</span>
      </div>
      <svg width={width} height={height + 4} style={{ marginTop: 8, overflow: "visible" }}>
        <rect x={0} y={0} width={width} height={height} fill="none" stroke={T.panelEdge} />
        <polyline points={pts.join(" ")} fill="none" stroke={T.accent} strokeWidth={2} />
        <line x1={fx} x2={fx} y1={0} y2={height} stroke={T.alert} strokeWidth={2} strokeDasharray="4 4" />
        <line x1={px} x2={px} y1={0} y2={height} stroke={T.text} strokeWidth={1} opacity={0.6} />
      </svg>
    </div>
  );
}

const CARD: Rect = { x: L.colX, y: L.header + L.pad, w: L.colW, h: L.H - L.timeline - 2 * L.pad - L.header };

/** "±0.8°" or "95% range 4.5–5.9 SD" for a close-up's headline number (transparency.showUncertainty). */
export function metricSureness(a: Analysis, ids: string[]): string | null {
  const tr = a.transparency;
  if (!tr?.showUncertainty) return null;
  const e = citedStats(a, ids);
  const s = e?.stats;
  if (!e || !s) return null;
  if (s.rangeLo !== undefined && s.rangeHi !== undefined) return COPY.range(s.rangeLo, s.rangeHi, " SD", tr.ci);
  if (s.plusMinus === undefined) return null;
  if (e.cueKind === "pitch_peak") return COPY.plusMinus(Math.max(1, Math.round(s.plusMinus)), 0, " Hz");
  if (e.cueKind === "head_tilt") return COPY.plusMinus(s.plusMinus, 1, "°");
  return null;
}

export function CloseUpCard({ a, tracks, st, box = CARD, chartH = 150 }: { a: Analysis; tracks: Tracks;
  st: EditState; box?: Rect; chartH?: number }): ReactNode {
  const c = st.closeUp!;
  const remaining = st.mode === "FREEZE" ? Math.max(0, c.holdS - st.u) : st.mode === "RESUME" ? 0 : c.holdS;
  const sure = metricSureness(a, c.evidenceIds);
  return (
    <div style={{ position: "absolute", left: box.x, top: box.y, width: box.w, height: box.h, background: T.panel,
      border: `1px solid ${T.panelEdge}`, borderRadius: 10, boxSizing: "border-box", padding: 26 }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span style={monoLabel}>{COPY.observation}</span>
        <span style={{ ...monoLabel, color: T.textMuted }}>{rateLabel(a, c.evidenceIds)}{fmtTime(c.freezeS)}</span>
      </div>
      <div data-k="closeup-title" style={{ fontSize: 34, fontWeight: 700, marginTop: 14, color: T.text }}>{c.title}</div>
      <div style={{ fontSize: 22, marginTop: 10, color: T.text, fontStyle: "italic" }}>{`“${c.quote}”`}</div>
      <div style={{ fontSize: 19, marginTop: 14, color: T.textMuted, lineHeight: 1.35 }}>{c.observation}</div>
      <div style={{ marginTop: 16, border: `1px solid ${T.panelEdge}`, borderRadius: 8, padding: "12px 16px" }}>
        <div style={{ ...monoLabel, fontSize: 12, color: T.textMuted }}>{COPY.possibleMeaning}</div>
        <div style={{ fontSize: 18, marginTop: 6, color: T.text, lineHeight: 1.35 }}>{c.possibleMeaning}</div>
      </div>
      <div style={{ display: "flex", alignItems: "baseline", gap: 16, marginTop: 18 }}>
        <span data-k="metric" style={{ fontSize: 54, fontWeight: 700, color: T.accent }}>{c.metric.value}</span>
        {sure && <span data-k="metric-unc" style={{ fontSize: 20, color: T.text, whiteSpace: "nowrap" }}>{sure}</span>}
        <span style={{ fontSize: 18, color: T.textMuted }}>{c.metric.label}</span>
      </div>
      <div style={{ marginTop: 14 }}>
        <MiniChart a={a} tracks={tracks} c={c} t={st.sourceTime} width={box.w - 52} height={chartH} />
      </div>
      <div style={{ position: "absolute", left: 26, right: 26, bottom: 22 }}>
        <div style={{ fontSize: 17, color: T.textMuted }}>{COPY.cannotTell(a.guest.pronoun)}</div>
        <div data-k="countdown" style={{ ...monoLabel, color: T.alert, marginTop: 10, fontSize: 15 }}>
          {COPY.resumesIn(remaining)}
        </div>
      </div>
    </div>
  );
}

export function CloseUpScreen(props: { a: Analysis; tracks: Tracks; st: EditState; media: MediaSlots; bars: number[] }):
  ReactNode {
  const { a, tracks, st, media, bars } = props;
  const c = st.closeUp!;
  return (
    <>
      <Header question={a.question} right={<CloseUpProgress index={c.index} count={a.closeUps.length} />} />
      <CloseUpStage a={a} st={st} media={media} />
      <CloseUpCard a={a} tracks={tracks} st={st} />
      <TimelineStrip a={a} t={st.sourceTime} bars={bars} activeCloseUp={c.index} quietRule={a.audio.quietRule} />
    </>
  );
}

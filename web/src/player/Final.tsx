// Screen 3 (final result): "Did he lie?" -> Inconclusive (orange) with the fixed explanation, the stance question
// and answer (green) with one summary line, and on the right the speaker's still at the pull quote, tagged
// "ANSWER mm:ss", IN HIS WORDS, the quote and a small waveform. Pure: (analysis, u) -> elements.
import type { ReactNode } from "react";
import type { Analysis } from "../types/analysis";
import { COPY } from "./copy";
import { Header, TruthPill, tileBox } from "./Live";
import type { Box, MediaSlots } from "./media";
import { L, T, monoLabel } from "./theme";

/** mm:ss, as the reel's "ANSWER 00:27" tag. */
export function fmtMinSec(t: number): string {
  const s = Math.max(0, Math.floor(t));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

/** Level bars (0..1) over [t0, t1] from the measured audio level. */
export function windowBars(a: Analysis, t0: number, t1: number, n: number, floorDbfs = -60): number[] {
  const out: number[] = [];
  const hop = a.audio.hopS;
  for (let i = 0; i < n; i++) {
    const s0 = t0 + ((t1 - t0) * i) / n;
    const s1 = t0 + ((t1 - t0) * (i + 1)) / n;
    let peak = floorDbfs;
    for (let k = Math.floor(s0 / hop); k <= Math.ceil(s1 / hop); k++) {
      const v = a.audio.levelDbfs[k];
      if (v !== undefined && v > peak) peak = v;
    }
    out.push(Math.max(0, Math.min(1, (peak - floorDbfs) / -floorDbfs)));
  }
  return out;
}

/** The still's view: the guest's face box widened to a head-and-shoulders tile of the given aspect. */
export function portraitView(a: Analysis, aspect: number): Box {
  const fb = a.final.pullQuote.faceBox;
  if (!fb) return [0, 0, a.source.width, a.source.height];
  const cx = fb[0] + fb[2] / 2;
  const cy = fb[1] + fb[3] * 0.62;
  return tileBox(cx, cy, Math.max(fb[2] * 2.4, fb[3] * 2.0 * aspect), aspect, a.source.width, a.source.height);
}

export function FinalScreen({ a, media }: { a: Analysis; media: MediaSlots }): ReactNode {
  const f = a.final;
  const p = a.guest.pronoun;
  const top = L.header + L.pad;
  const h = L.H - top - L.pad;
  const leftW = L.videoW;
  const stillW = L.colW - 52;
  const stillH = Math.round(stillW * 0.75);
  const quoteEnd = Math.min(a.source.durationS, f.pullQuote.atS + 3);
  const bars = windowBars(a, Math.max(0, f.pullQuote.atS - 0.5), quoteEnd, 48);
  return (
    <div style={{ position: "absolute", inset: 0, background: T.bg }}>
      <Header question={a.question} right={<TruthPill />} />
      <div style={{ position: "absolute", left: L.pad, top, width: leftW, height: h, background: T.panel,
        border: `1px solid ${T.panelEdge}`, borderRadius: 10, boxSizing: "border-box", padding: "44px 52px",
        display: "flex", flexDirection: "column", justifyContent: "center" }}>
        <div style={{ ...monoLabel, fontSize: 18, position: "absolute", left: 52, top: 44 }}>{COPY.finalResult}</div>
        <div style={{ fontSize: 40, color: T.text }}>{COPY.didLie(p)}</div>
        <div data-k="verdict" style={{ fontSize: 96, fontWeight: 800, color: T.alert, marginTop: 6, lineHeight: 1.05 }}>
          {f.lieVerdict}
        </div>
        <div style={{ fontSize: 26, color: T.textMuted, marginTop: 14 }}>{COPY.lieExplanation(p)}</div>
        <div style={{ height: 1, background: T.panelEdge, margin: "44px 0" }} />
        <div style={{ fontSize: 40, color: T.text }}>{f.stanceQuestion}</div>
        <div data-k="stance" style={{ fontSize: 72, fontWeight: 800, color: T.accent, marginTop: 6, lineHeight: 1.1 }}>
          {f.stanceAnswer}
        </div>
        <div style={{ fontSize: 26, color: T.textMuted, marginTop: 14, lineHeight: 1.35 }}>{f.stanceSummary}</div>
      </div>
      <div style={{ position: "absolute", left: L.colX, top, width: L.colW, height: h, background: T.panel,
        border: `1px solid ${T.panelEdge}`, borderRadius: 10, boxSizing: "border-box", padding: 26,
        display: "flex", flexDirection: "column", justifyContent: "center" }}>
        <div style={{ position: "relative", width: stillW, height: stillH, borderRadius: 8, overflow: "hidden",
          background: "#000" }}>
          {f.pullQuote.image && (
            <media.Video t={f.pullQuote.atS} view={portraitView(a, stillW / stillH)} width={stillW} height={stillH}
              still={f.pullQuote.image} />
          )}
          <div data-k="answer-tag" style={{ position: "absolute", left: 14, top: 14, ...monoLabel, color: T.text,
            fontSize: 15, background: "rgba(16,27,31,0.85)", borderRadius: 6, padding: "6px 12px" }}>
            {`${COPY.answerAt} ${fmtMinSec(f.pullQuote.atS)}`}
          </div>
        </div>
        <div style={{ ...monoLabel, marginTop: 26 }}>{COPY.inWords(p)}</div>
        <div data-k="pull-quote" style={{ fontSize: 34, fontWeight: 600, color: T.text, marginTop: 12, lineHeight: 1.25 }}>
          {`“${f.pullQuote.text}”`}
        </div>
        <svg width={stillW} height={60} style={{ marginTop: 26 }}>
          {bars.map((v, i) => {
            const bw = stillW / bars.length;
            const hgt = Math.max(2, v * 56);
            return <rect key={i} x={i * bw} y={30 - hgt / 2} width={Math.max(1, bw - 3)} height={hgt} rx={1.5}
              fill={T.accent} opacity={0.85} />;
          })}
        </svg>
      </div>
    </div>
  );
}

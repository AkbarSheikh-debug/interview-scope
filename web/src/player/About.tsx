// "About these numbers" (transparency.showAboutScreen; never in the reel): after the final result, one screen that
// says what each readout measures and how sure it is in this clip. Every number comes from analysis.transparency,
// which s06b_quality and s15 measured; the words are fixed copy. Pure: (analysis, geometry) -> elements.
import type { ReactNode } from "react";
import type { Analysis, Transparency } from "../types/analysis";
import { COPY } from "./copy";
import { T, monoLabel } from "./theme";

interface Cell {
  key: string;
  label: string;
  lines: (string | null)[];
  chips?: string[];
  tone?: "alert";
  /** Every line in full colour (no muted "what it measures" first line). */
  plain?: boolean;
  /** A muted line under the chips. */
  after?: string;
}

export function aboutCells(a: Analysis, tr: Transparency): Cell[] {
  const ab = COPY.about;
  const p = a.guest.pronoun;
  const pq = tr.pitch;
  const f = tr.face;
  const pitchSure = pq.agreePct !== undefined && pq.medianAbsDiffHz !== undefined
    ? ab.pitchSure(pq.agreeWithinPct, pq.agreePct, pq.jointFrames, pq.medianAbsDiffHz) : null;
  const baseline = pq.baselineLoHz !== undefined && pq.baselineHiHz !== undefined
    ? ab.pitchBaseline(p, a.guest.pitchBaselineHz, pq.baselineLoHz, pq.baselineHiHz, tr.ci) : null;
  const tiltSure = f.tiltMedianUncDeg !== undefined && f.highYawPct !== undefined
    ? ab.tiltSure(f.tiltMedianUncDeg, f.highYawPct, f.highYawDeg) : null;
  const mouthSure = f.mouthMedianUncPxFr !== undefined ? ab.mouthSure(f.mouthMedianUncPxFr) : null;
  const chips = [...tr.baseRates].filter((r) => r.found > 0).sort((x, y) => y.found - x.found)
    .map((r) => `${r.found} ${COPY.kindPlural[r.cueKind] ?? r.cueKind}${r.perMin === undefined ? ""
      : ` · ${r.perMin.toFixed(1)}/min`}`);
  return [
    { key: "pitch", label: ab.pitchLabel, lines: [ab.pitchWhat(pq.tracker, pq.crosscheck), pitchSure, baseline] },
    { key: "tilt", label: ab.tiltLabel, lines: [ab.tiltWhat, tiltSure] },
    { key: "mouth", label: ab.mouthLabel, lines: [ab.mouthWhat, mouthSure] },
    { key: "brow", label: ab.browLabel, lines: [ab.browWhat(p), ab.browSure(tr.ci)] },
    { key: "common", label: ab.commonLabel, lines: [ab.commonWhat(p, tr.guestSpeechMin)], chips,
      after: ab.commonShown(a.closeUps.length) },
    { key: "limits", label: ab.limitsLabel, lines: [ab.limits], tone: "alert", plain: true },
  ];
}

function CellView({ c, w, h, fs }: { c: Cell; w: number; h: number; fs: number }): ReactNode {
  return (
    <div data-k={`about-${c.key}`} style={{ width: w, height: h, boxSizing: "border-box", padding: "22px 26px",
      background: T.panel, border: `1px solid ${c.tone === "alert" ? T.alert : T.panelEdge}`, borderRadius: 10,
      overflow: "hidden" }}>
      <div style={{ ...monoLabel, fontSize: 16, color: c.tone === "alert" ? T.alert : T.accent }}>{c.label}</div>
      {c.lines.filter((x): x is string => !!x).map((line, i) => (
        <div key={i} style={{ fontSize: i === 0 && !c.plain ? fs - 2 : fs,
          color: i === 0 && !c.plain ? T.textMuted : T.text, marginTop: 10, lineHeight: 1.32 }}>{line}</div>
      ))}
      {c.chips && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 12 }}>
          {c.chips.map((x) => (
            <span key={x} style={{ fontFamily: T.mono, fontSize: fs - 8, color: T.text, background: T.bg,
              border: `1px solid ${T.panelEdge}`, borderRadius: 6, padding: "3px 8px", whiteSpace: "nowrap" }}>{x}</span>
          ))}
        </div>
      )}
      {c.after && <div style={{ fontSize: fs - 2, color: T.textMuted, marginTop: 12, lineHeight: 1.32 }}>{c.after}</div>}
    </div>
  );
}

/** The screen's body inside a box: a title row, then the six cells in `cols` columns. */
export function AboutBody({ a, x, y, w, h, cols, fs }: { a: Analysis; x: number; y: number; w: number; h: number;
  cols: number; fs: number }): ReactNode {
  const tr = a.transparency;
  if (!tr) return null;
  const cells = aboutCells(a, tr);
  const gap = 20;
  const titleH = 84;
  const rows = Math.ceil(cells.length / cols);
  const cw = (w - gap * (cols - 1)) / cols;
  const ch = (h - titleH - gap * (rows - 1)) / rows;
  return (
    <div data-k="about" style={{ position: "absolute", left: x, top: y, width: w, height: h }}>
      <div style={{ ...monoLabel, fontSize: 20 }}>{COPY.about.title}</div>
      <div style={{ fontSize: fs + 2, color: T.text, marginTop: 10 }}>{COPY.about.intro}</div>
      {cells.map((c, i) => (
        <div key={c.key} style={{ position: "absolute", left: (i % cols) * (cw + gap),
          top: titleH + Math.floor(i / cols) * (ch + gap) }}>
          <CellView c={c} w={cw} h={ch} fs={fs} />
        </div>
      ))}
    </div>
  );
}

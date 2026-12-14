// The transparency extras ("how sure is each number"): off, the reel fixture renders exactly as before (screens.test
// snapshots); on, the readouts gain a "±", cards and close-ups gain a base rate, and an "About these numbers" screen
// follows the final result. Snapshot of the extras-on screens, wide and vertical.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { parseTracks } from "../src/lib/tracks";
import { buildEditList, outputForSource, stateAt, totalDuration } from "../src/player/editlist";
import { ExportFrame } from "../src/player/Export";
import type { ExportLayout } from "../src/player/layout";
import type { MediaSlots } from "../src/player/media";
import { layersAt } from "../src/player/Player";
import type { Analysis, Transparency } from "../src/types/analysis";

const dir = resolve(import.meta.dirname, "../../fixtures/reel");
const reel = JSON.parse(readFileSync(resolve(dir, "analysis.json"), "utf8")) as Analysis;
const buf = readFileSync(resolve(dir, "tracks.f32"));
const tracks = parseTracks(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), reel.tracksMeta);
const media: MediaSlots = { Video: (): ReactNode => createElement("video-slot") };

const TR: Transparency = {
  showUncertainty: true,
  showBaseRates: true,
  showAboutScreen: true,
  aboutScreenS: 9,
  ci: 0.95,
  guestSpeechMin: 0.62,
  pitch: { tracker: "parselmouth", crosscheck: "pyin", agreeWithinPct: 10, agreePct: 96.4, jointFrames: 2210,
    medianAbsDiffHz: 1.3, baselineLoHz: 116.2, baselineHiHz: 121.9 },
  face: { tiltMedianUncDeg: 0.31, mouthMedianUncPxFr: 0.14, highYawPct: 3, highYawDeg: 25 },
  baseRates: [
    { cueKind: "pitch_peak", found: 7, shown: 3, perMin: 11.3 },
    { cueKind: "brow_raise", found: 2, shown: 1, perMin: 3.2 },
    { cueKind: "head_tilt", found: 3, shown: 1, perMin: 4.8 },
  ],
};

/** The reel fixture with every extra switched on and made-up stats on its evidence (layout only). */
function withExtras(on: Partial<Transparency> = {}): Analysis {
  const stats: Record<string, NonNullable<Analysis["evidence"][number]["stats"]>> = {
    pitch_peak: { kindCount: 7, kindPerMin: 11.3, plusMinus: 1.6 },
    brow_raise: { kindCount: 2, kindPerMin: 3.2, rangeLo: 2.7, rangeHi: 3.9 },
    head_tilt: { kindCount: 3, kindPerMin: 4.8, plusMinus: 0.4 },
  };
  return {
    ...reel,
    evidence: reel.evidence.map((e) => ({ ...e, stats: stats[e.cueKind] ?? { kindCount: 1 } })),
    transparency: { ...TR, ...on },
  };
}

function render(an: Analysis, layout: ExportLayout, outputTime: number): string {
  return renderToStaticMarkup(createElement(ExportFrame, { layout, analysis: an, tracks, outputTime, media }));
}

const text = (html: string): string => html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ");
const hash = (v: string): string => createHash("sha256").update(v).digest("hex").slice(0, 12);

describe("edit list", () => {
  it("adds an ABOUT segment after FINAL only when switched on", () => {
    const off = buildEditList(reel);
    expect(off.some((s) => s.mode === "ABOUT")).toBe(false);
    const on = buildEditList(withExtras());
    const last = on[on.length - 1]!;
    expect(last.mode).toBe("ABOUT");
    expect(on[on.length - 2]!.mode).toBe("FINAL");
    expect(last.out1 - last.out0).toBeCloseTo(reel.timing.crossfadeS + TR.aboutScreenS, 9);
    expect(totalDuration(on)).toBeCloseTo(totalDuration(off) + reel.timing.crossfadeS + TR.aboutScreenS, 9);
    // the rest of the timeline is untouched
    expect(on.slice(0, -1)).toEqual(off);
    expect(buildEditList(withExtras({ showAboutScreen: false }))).toEqual(off);
  });

  it("fades the about screen in over the final result", () => {
    const an = withExtras();
    const segs = buildEditList(an);
    const ab = segs[segs.length - 1]!;
    expect(layersAt(an, stateAt(an, segs, ab.out0)).about).toBe(0);
    expect(layersAt(an, stateAt(an, segs, ab.out0 + an.timing.crossfadeS)).about).toBeCloseTo(1, 9);
    expect(layersAt(an, stateAt(an, segs, ab.out0 - 0.1)).about).toBe(0);
  });
});

describe("screens with the extras on", () => {
  const an = withExtras();
  const segs = buildEditList(an);
  const liveT = outputForSource(segs, 118 / an.source.fps); // the reel's pitch readout moment (147 Hz)

  it("shows ± beside pitch, lens tilt and mouth only when switched on", () => {
    const on = text(render(an, "wide", liveT));
    expect(on).toMatch(/\d+ Hz ±\d+/);
    expect(on).toMatch(/° ±\d\.\d/);
    expect(on).toMatch(/±\d\.\d px\/fr/);
    const off = text(render(withExtras({ showUncertainty: false }), "wide", liveT));
    expect(off).not.toContain("±");
    expect(text(render(reel, "wide", liveT))).not.toContain("±");
  });

  it("shows a base rate on the event card and close-ups only when switched on", () => {
    const t = an.events[1]!.atS + 0.2;
    expect(render(an, "wide", t)).toContain('data-k="base-rate"');
    expect(render(withExtras({ showBaseRates: false }), "wide", t)).not.toContain('data-k="base-rate"');
    const fz = segs.find((s) => s.mode === "FREEZE")!;
    expect(text(render(an, "wide", (fz.out0 + fz.out1) / 2))).toMatch(/1 of \d+/);
  });

  it("gives each close-up metric its range or ±", () => {
    for (const fz of segs.filter((s) => s.mode === "FREEZE")) {
      const html = render(an, "wide", (fz.out0 + fz.out1) / 2);
      const c = an.closeUps.find((x) => x.index === fz.closeUp)!;
      const kinds = c.evidenceIds.map((id) => an.evidence.find((e) => e.id === id)!.cueKind);
      if (kinds.some((k) => ["pitch_peak", "brow_raise", "head_tilt"].includes(k))) {
        expect(html, `close-up ${c.index}`).toContain('data-k="metric-unc"');
      }
    }
  });

  it("draws the about screen with numbers from analysis.transparency, wide and vertical", () => {
    const ab = segs[segs.length - 1]!;
    for (const layout of ["wide", "vertical"] as const) {
      const html = render(an, layout, ab.out1 - 0.3);
      const tx = text(html);
      expect(tx).toContain("ABOUT THESE NUMBERS");
      expect(tx).toContain("96.4% of 2,210 voiced frames");
      expect(tx).toContain("116.2–121.9 Hz");
      expect(tx).toContain("±0.31°");
      expect(tx).toContain("7 pitch peaks · 11.3/min");
      expect(tx).toContain("0.6 minutes");
      expect((html.match(/data-k="about-/g) ?? []).length).toBe(6);
      expect(html).not.toContain('data-layer="final"');
      expect(`${layout}:${hash(html)}:${html.length}`).toMatchSnapshot();
    }
  });

  it("is a pure function of the output time", () => {
    const t = totalDuration(segs) - 0.2;
    expect(render(an, "wide", t)).toBe(render(an, "wide", t));
  });
});

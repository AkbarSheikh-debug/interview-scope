// Snapshot of every screen at fixed output times: the reel fixture rendered to static
// markup through ExportFrame, wide and vertical, at LIVE, each close-up's SLOWING / FREEZE / RESUME, the CUTAWAY
// hold and the final screen. The player is a pure function of (analysis, tracks, outputTime), so the markup is
// stable; any visual change shows up here as a snapshot diff to review (`npx vitest run -u` to accept it).
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { parseTracks } from "../src/lib/tracks";
import { buildEditList, totalDuration } from "../src/player/editlist";
import { ExportFrame } from "../src/player/Export";
import type { ExportLayout } from "../src/player/layout";
import type { MediaSlots, VideoSlotProps } from "../src/player/media";
import type { Analysis } from "../src/types/analysis";

const dir = resolve(import.meta.dirname, "../../fixtures/reel");
const a = JSON.parse(readFileSync(resolve(dir, "analysis.json"), "utf8")) as Analysis;
const buf = readFileSync(resolve(dir, "tracks.f32"));
const tracks = parseTracks(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), a.tracksMeta);
const segs = buildEditList(a);

// A video slot that records what it was asked to draw, so the snapshot covers source time, view and still.
const r = (v: number) => Math.round(v * 1000) / 1000;
const media: MediaSlots = {
  Video: ({ t, view, width, height, main, still, stillBox }: VideoSlotProps): ReactNode =>
    createElement("video-slot", { t: r(t), view: view.map(r).join(","), size: `${r(width)}x${r(height)}`,
      main: main ? "1" : undefined, still, "still-box": stillBox?.map(r).join(",") }),
};

function render(an: Analysis, layout: ExportLayout, outputTime: number): string {
  return renderToStaticMarkup(createElement(ExportFrame, { layout, analysis: an, tracks, outputTime, media }));
}

/** Long attribute values (chart paths) and long runs of <rect> (waveform bars) become a count and a hash: any change
 * still shows, but the snapshot stays readable. One element per line. */
const hash = (v: string): string => createHash("sha256").update(v).digest("hex").slice(0, 12);
const compact = (html: string): string =>
  html
    .replace(/="([^"]{200,})"/g, (_, v: string) => `="#${v.length}:${hash(v)}"`)
    .replace(/(?:<rect [^>]*><\/rect>){20,}/g, (run) => `<rect-run n="${run.split("</rect>").length - 1}" ` +
      `hash="${hash(run)}"></rect-run>`)
    .replace(/></g, ">\n<");

/** Named output times: two live moments, the middle of every close-up phase, the CUTAWAY hold and the final. */
function times(an: Analysis): [string, number][] {
  const s = buildEditList(an);
  const out: [string, number][] = [["live_start", 0.5]];
  const live = s.filter((x) => x.mode === "LIVE");
  const mid = live[Math.floor(live.length / 2)]!;
  out.push(["live_mid", (mid.out0 + mid.out1) / 2]);
  for (const seg of s.filter((x) => x.closeUp !== null)) {
    out.push([`closeup${seg.closeUp}_${seg.mode.toLowerCase()}`, (seg.out0 + seg.out1) / 2]);
  }
  const fin = s[s.length - 1]!;
  out.push(["final_cutaway", fin.out0 + an.timing.crossfadeS / 2]);
  out.push(["final", fin.out1 - 0.5]);
  return out;
}

describe("screens at fixed output times", () => {
  for (const layout of ["wide", "vertical"] as const) {
    for (const [name, t] of times(a)) {
      it(`${layout} ${name}`, () => {
        const html = render(a, layout, t);
        expect(html).toBe(render(a, layout, t)); // pure: same input, same markup
        expect(compact(html)).toMatchSnapshot();
      });
    }
  }

  it("covers every mode of the edit list", () => {
    const modes = new Set(times(a).map(([n]) => n.split("_").pop()));
    for (const m of ["slowing", "freeze", "resume"]) expect(modes).toContain(m);
    expect(times(a).at(-1)![1]).toBeLessThan(totalDuration(segs));
  });
});

describe("extras appear only when set", () => {
  const c0 = a.closeUps.find((c) => c.freezeS > c.atS)!;
  const n = 6;
  const step = (c0.freezeS - c0.atS) / (n - 1);
  const frames = Array.from({ length: n }, (_, i) => `slowmo/01/f${i}.jpg`) as [string, string, ...string[]];
  const extra: Analysis = {
    ...a,
    source: { ...a.source, credit: "Video: test credit" },
    closeUps: a.closeUps.map((c) => (c === c0 ? { ...c, freezeImage: "freeze/01.png", slowClip: { t0S: c.atS, stepS: step, frames,
      detail: frames.map((f) => f.replace("/f", "/d")), detailBox: [10, 20, 300, 300] } } : c)),
  };
  const slowing = buildEditList(extra).find((s) => s.closeUp === c0.index && s.mode === "SLOWING")!;
  const mid = (slowing.out0 + slowing.out1) / 2;

  it("the reel fixture shows neither a credit nor an INTERPOLATED tag", () => {
    for (const layout of ["wide", "vertical"] as const) {
      for (const [, t] of times(a)) {
        const html = render(a, layout, t);
        expect(html).not.toContain('data-k="credit"');
        expect(html).not.toContain('data-k="interpolated"');
      }
    }
  });

  it("credit under the stage, interpolated frames and their tag while slowing only", () => {
    for (const layout of ["wide", "vertical"] as const) {
      const html = render(extra, layout, mid);
      expect(html).toContain("Video: test credit");
      expect(html).toContain('data-k="interpolated"');
      expect(html).toMatch(/still="slowmo\/01\/f\d\.jpg"/);
      expect(html).toContain('still-box="10,20,300,300"');
      const freeze = render(extra, layout, slowing.out1 + 0.5);
      expect(freeze).not.toContain("slowmo/");
      expect(freeze).toContain('still="freeze/01.png"'); // the real still, never an interpolated frame
      expect(render(extra, layout, totalDuration(buildEditList(extra)) - 0.5)).not.toContain('data-k="credit"');
    }
  });
});

// Phase 5: the edit list maps output time to modes and source time without gaps or jumps.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { buildEditList, closeUpStart, outputForSource, slowFrameAt, stateAt, totalDuration } from "../src/player/editlist";
import type { Analysis } from "../src/types/analysis";

const a = JSON.parse(readFileSync(resolve(import.meta.dirname, "../../fixtures/reel/analysis.json"), "utf8")) as Analysis;
const segs = buildEditList(a);

describe("edit list", () => {
  it("is contiguous and ends on FINAL", () => {
    for (let i = 1; i < segs.length; i++) expect(segs[i]!.out0).toBeCloseTo(segs[i - 1]!.out1, 9);
    expect(segs[segs.length - 1]!.mode).toBe("FINAL");
    expect(segs[0]!.out0).toBe(0);
  });

  it("plays every close-up in order: SLOWING, FREEZE, RESUME", () => {
    const seq = segs.filter((s) => s.closeUp !== null).map((s) => `${s.closeUp}${s.mode[0]}`);
    // a close-up that freezes without slow motion (reel 04: atS == freezeS) has no SLOWING segment
    const want = a.closeUps.flatMap((c) => [...(c.freezeS > c.atS ? [`${c.index}S`] : []), `${c.index}F`, `${c.index}R`]);
    expect(seq).toEqual(want);
  });

  it("source time never runs backwards and covers the whole clip", () => {
    let last = -1;
    for (let t = 0; t < totalDuration(segs); t += 0.01) {
      const s = stateAt(a, segs, t).sourceTime;
      expect(s).toBeGreaterThanOrEqual(last - 1e-9);
      last = s;
    }
    expect(last).toBeCloseTo(a.source.durationS, 6);
  });

  it("holds the freeze frame and the slow rate", () => {
    for (const c of a.closeUps) {
      const f = segs.find((s) => s.closeUp === c.index && s.mode === "FREEZE")!;
      expect(f.out1 - f.out0).toBeCloseTo(c.holdS, 9);
      const mid = stateAt(a, segs, (f.out0 + f.out1) / 2);
      expect(mid.mode).toBe("FREEZE");
      expect(mid.sourceTime).toBeCloseTo(c.freezeS, 9);
      const sl = segs.find((s) => s.closeUp === c.index && s.mode === "SLOWING");
      if (sl) expect((sl.src1 - sl.src0) / (sl.out1 - sl.out0)).toBeCloseTo(c.slowRate, 9);
    }
  });

  it("the finished video is source + slow-motion stretch + holds + final screen", () => {
    const stretch = segs.filter((s) => s.mode === "SLOWING").reduce((n, s) => n + (s.out1 - s.out0) - (s.src1 - s.src0), 0);
    const holds = a.closeUps.reduce((n, c) => n + c.holdS, 0);
    const resume = segs.filter((s) => s.mode === "RESUME").reduce((n, s) => n + (s.out1 - s.out0) - (s.src1 - s.src0), 0);
    const want = a.source.durationS + stretch + holds + resume + a.timing.crossfadeS + a.timing.finalScreenS;
    expect(totalDuration(segs)).toBeCloseTo(want, 6);
  });

  it("maps source times back to live output times", () => {
    const t = outputForSource(segs, 3.3);
    const st = stateAt(a, segs, t);
    expect(st.mode).toBe("LIVE");
    expect(st.sourceTime).toBeCloseTo(3.3, 6);
    expect(stateAt(a, segs, closeUpStart(segs, 2)).closeUp?.index).toBe(2);
  });
});

describe("interpolated slow motion", () => {
  // the first close-up that slows, given a synthetic lead-in grid: 1/25 s source frames interpolated 8x
  const c0 = a.closeUps.find((c) => c.freezeS > c.atS)!;
  const step = c0.slowRate / 25;
  const t0 = Math.floor(c0.atS * 25) / 25;
  const n = Math.floor((c0.freezeS - t0) / step + 1e-6) + 1;
  const frames = Array.from({ length: n }, (_, i) => `slowmo/01/f${String(i).padStart(3, "0")}.jpg`) as [string, string,
    ...string[]];
  const withClip: Analysis = {
    ...a,
    closeUps: a.closeUps.map((c) => (c === c0 ? { ...c, slowClip: { t0S: t0, stepS: step, frames,
      detail: frames.map((f) => f.replace("/f", "/d")), detailBox: [100, 100, 400, 400] } } : c)),
  };
  const s2 = buildEditList(withClip);
  const seg = s2.find((s) => s.closeUp === c0.index && s.mode === "SLOWING")!;

  it("shows the grid frame nearest the source time during SLOWING only", () => {
    for (let k = 0; k <= 20; k++) {
      const st = stateAt(withClip, s2, seg.out0 + ((seg.out1 - seg.out0) * k) / 20 - 1e-6 * (k === 20 ? 1 : 0));
      const f = slowFrameAt(st)!;
      const i = Math.round((st.sourceTime - t0) / step);
      expect(f.still).toBe(frames[Math.min(n - 1, i)]);
      expect(f.detail!.box).toEqual([100, 100, 400, 400]);
    }
    expect(slowFrameAt(stateAt(withClip, s2, seg.out1 + 0.01))).toBeNull(); // FREEZE: the real still, never these
    expect(slowFrameAt(stateAt(withClip, s2, seg.out0 - 0.01))).toBeNull(); // LIVE
  });

  it("is absent without a slowClip (fast profile)", () => {
    const st = stateAt(a, segs, (seg.out0 + seg.out1) / 2);
    expect(st.mode).toBe("SLOWING");
    expect(slowFrameAt(st)).toBeNull();
  });
});

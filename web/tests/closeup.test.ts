// Phase 5: close-up projection (overlays land on the zoomed landmarks), layer cross-fades, final-screen helpers
// and the web host clock across edit-list modes.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { step, type VideoLike } from "../src/app/clock";
import { project, stageView } from "../src/player/CloseUp";
import { buildEditList, stateAt, totalDuration } from "../src/player/editlist";
import { fmtMinSec, portraitView, windowBars } from "../src/player/Final";
import { STAGE } from "../src/player/Live";
import { layersAt, stageTime } from "../src/player/Player";
import type { Analysis } from "../src/types/analysis";

const a = JSON.parse(readFileSync(resolve(import.meta.dirname, "../../fixtures/reel/analysis.json"), "utf8")) as Analysis;
const segs = buildEditList(a);
const at = (mode: string, index: number, frac: number) => {
  const s = segs.find((x) => x.mode === mode && x.closeUp === index)!;
  return stateAt(a, segs, s.out0 + (s.out1 - s.out0) * frac);
};

describe("close-up projection", () => {
  it("zooms from the full frame to the crop box while slowing and back on resume", () => {
    const c = a.closeUps.find((x) => x.freezeS > x.atS)!;
    const full = [0, 0, a.source.width, a.source.height];
    stageView(a, at("SLOWING", c.index, 0)).forEach((v, i) => expect(v).toBeCloseTo(full[i]!, 6));
    stageView(a, at("FREEZE", c.index, 0.5)).forEach((v, i) => expect(v).toBeCloseTo(c.cropBox[i]!, 9));
    stageView(a, at("RESUME", c.index, 0.999)).forEach((v, i) => expect(v).toBeCloseTo(full[i]!, 0));
  });

  it("maps the crop box exactly onto the stage, so every landmark lands within 3 px", () => {
    for (const c of a.closeUps) {
      const v = c.cropBox;
      expect(v[2] / v[3]).toBeCloseTo(STAGE.w / STAGE.h, 2); // same aspect: no letterbox, no stretch
      const [x0, y0] = project(v, [v[0], v[1]]);
      const [x1, y1] = project(v, [v[0] + v[2], v[1] + v[3]]);
      expect([x0, y0]).toEqual([0, 0]);
      expect(Math.abs(x1 - STAGE.w)).toBeLessThan(1e-6);
      expect(Math.abs(y1 - STAGE.h)).toBeLessThan(3);
      // the video slot places source pixels with the same scale; a landmark's on-screen position is
      // (p - crop.xy) * stage.w / crop.w, compare with an independent computation
      const s = STAGE.w / v[2];
      for (const line of c.overlay.polylines) {
        for (const p of line) {
          const [px, py] = project(v, p as [number, number]);
          expect(Math.hypot(px - (p[0]! - v[0]) * s, py - (p[1]! - v[1]) * s)).toBeLessThan(3);
          expect(px).toBeGreaterThanOrEqual(-3);
          expect(px).toBeLessThanOrEqual(STAGE.w + 3);
          expect(py).toBeGreaterThanOrEqual(-3);
          expect(py).toBeLessThanOrEqual(STAGE.h + 3);
        }
      }
    }
  });
});

describe("layers", () => {
  it("live and close-up opacities always sum to 1 outside FINAL, and FINAL fades in after the CUTAWAY hold", () => {
    for (let t = 0; t < totalDuration(segs); t += 0.05) {
      const st = stateAt(a, segs, t);
      const l = layersAt(a, st);
      if (st.mode !== "FINAL") expect(l.live + l.closeUp).toBeCloseTo(1, 9);
      for (const v of [l.live, l.closeUp, l.final]) expect(v >= 0 && v <= 1).toBe(true);
    }
    const fin = segs[segs.length - 1]!;
    expect(layersAt(a, stateAt(a, segs, fin.out0 + a.timing.crossfadeS * 0.5)).final).toBe(0);
    expect(layersAt(a, stateAt(a, segs, fin.out1 - 0.01)).final).toBe(1);
    expect(stageTime(a, stateAt(a, segs, fin.out1 - 0.01))).toBeLessThan(a.source.durationS);
  });
});

describe("final screen helpers", () => {
  it("formats the ANSWER tag as mm:ss and frames the speaker", () => {
    expect(fmtMinSec(27.9)).toBe("00:27");
    expect(fmtMinSec(197.93)).toBe("03:17");
    expect(portraitView(a, 4 / 3)).toEqual([0, 0, a.source.width, a.source.height]); // no face box: whole frame
    const withFace = { ...a, final: { ...a.final, pullQuote: { ...a.final.pullQuote, faceBox: [600, 120, 160, 190] } } };
    const v = portraitView(withFace as Analysis, 4 / 3);
    expect(v[2] / v[3]).toBeCloseTo(4 / 3, 6);
    expect(v[0]).toBeGreaterThanOrEqual(0);
    expect(v[0] + v[2]).toBeLessThanOrEqual(a.source.width + 1e-6);
    const bars = windowBars(a, 0, 3, 24);
    expect(bars).toHaveLength(24);
    for (const b of bars) expect(b >= 0 && b <= 1).toBe(true);
  });
});

class FakeVideo implements VideoLike {
  currentTime = 0;
  paused = true;
  muted = false;
  playbackRate = 1;
  play() {
    this.paused = false;
  }
  pause() {
    this.paused = true;
  }
  /** Advance like a real element would over dt seconds of wall time. */
  run(dt: number) {
    if (!this.paused) this.currentTime += dt * this.playbackRate;
  }
}

describe("web host clock", () => {
  it("plays the whole edit list: audio only in LIVE, slow rate in SLOWING, held on the freeze frame", () => {
    const v = new FakeVideo();
    const dt = 1 / 60;
    let out = 0;
    const seen = new Set<string>();
    for (let i = 0; i < 200000 && out < totalDuration(segs) - 1e-6; i++) {
      out = step(a, segs, out, dt, v);
      const st = stateAt(a, segs, out);
      if (st.mode === "LIVE" && !v.paused) {
        expect(v.muted).toBe(false);
        expect(v.playbackRate).toBe(1);
      }
      if (st.mode === "SLOWING" && !v.paused) {
        expect(v.muted).toBe(true);
        expect(v.playbackRate).toBeCloseTo(Math.max(0.0625, st.seg.rate), 9);
      }
      if (st.mode === "FREEZE" && st.u > 2 * dt) {
        expect(v.paused).toBe(true);
        expect(Math.abs(v.currentTime - st.sourceTime)).toBeLessThan(0.5 / a.source.fps); // same frame
      }
      seen.add(`${st.mode}${st.closeUp?.index ?? ""}`);
      v.run(dt);
    }
    expect(out).toBeCloseTo(totalDuration(segs), 6);
    for (const c of a.closeUps) expect(seen.has(`FREEZE${c.index}`)).toBe(true);
    expect(seen.has("FINAL")).toBe(true);
  });

  it("runs on the wall clock when there is no video (reel fixture)", () => {
    expect(step(a, segs, 1, 0.5, null)).toBeCloseTo(1.5, 9);
  });
});

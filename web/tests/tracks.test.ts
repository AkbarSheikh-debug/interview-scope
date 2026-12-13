// Phase 0 "Done when": Python writes tracks.f32, TypeScript reads back the same numbers.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { parseTracks } from "../src/lib/tracks";
import type { Analysis } from "../src/types/analysis";
import { CHANNEL_NAMES, FAST_CHANNELS, type ChannelName } from "../src/types/channels";

const REEL = resolve(import.meta.dirname, "../../fixtures/reel");

interface Expected {
  numChannels: number;
  numFrames: number;
  channels: Record<string, { nanCount: number; finiteSum: number; samples: Record<string, number | null> }>;
}

const analysis = JSON.parse(readFileSync(resolve(REEL, "analysis.json"), "utf8")) as Analysis;
const expected = JSON.parse(readFileSync(resolve(REEL, "tracks.expected.json"), "utf8")) as Expected;
const raw = readFileSync(resolve(REEL, "tracks.f32"));
const buffer = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
const tracks = parseTracks(buffer, analysis.tracksMeta);

describe("tracks.f32 written by Python", () => {
  it("has the shape declared in analysis.json", () => {
    expect(tracks.numChannels).toBe(expected.numChannels);
    expect(tracks.numFrames).toBe(expected.numFrames);
    expect(analysis.tracksMeta.channelNames).toEqual([...FAST_CHANNELS]);
  });

  it("reads back the exact float32 values, NaN counts and sums for every channel", () => {
    for (const [name, exp] of Object.entries(expected.channels)) {
      const col = tracks.channel(name as ChannelName);
      let nan = 0;
      let sum = 0;
      for (const v of col) {
        if (Number.isNaN(v)) nan++;
        else sum += v;
      }
      expect(nan, `${name} NaN count`).toBe(exp.nanCount);
      expect(sum, `${name} sum`).toBe(exp.finiteSum);
      for (const [frame, value] of Object.entries(exp.samples)) {
        const got = tracks.value(name as ChannelName, Number(frame));
        if (value === null) expect(Number.isNaN(got), `${name}[${frame}] is NaN`).toBe(true);
        else expect(got, `${name}[${frame}]`).toBe(value);
      }
    }
  });

  it("carries the reel's readouts", () => {
    const fps = analysis.source.fps;
    expect(Math.round(tracks.value("disp_pitch_hz", 118))).toBe(147);
    expect(Math.round(tracks.value("disp_pitch_pct", 118))).toBe(24); // +24% vs 119 Hz median
    expect(tracks.value("lens_tilt_deg", Math.round(36.33 * fps))).toBeCloseTo(24.7, 4);
    expect(tracks.value("mouth_flow_px_fr", 118)).toBeCloseTo(1.3, 4);
    expect(Number.isNaN(tracks.value("face_x", Math.round(45 * fps)))).toBe(true); // cutaway
  });

  it("rejects a file whose size does not match the metadata", () => {
    expect(() => parseTracks(buffer.slice(4), analysis.tracksMeta)).toThrow(/bytes/);
  });

  it("only uses channel names known to channels.ts", () => {
    for (const n of analysis.tracksMeta.channelNames) expect(CHANNEL_NAMES).toContain(n);
  });
});

describe("analysis.json fixture", () => {
  it("keeps the verdict fixed", () => {
    expect(analysis.final.lieVerdict).toBe("Inconclusive");
    expect(analysis.closeUps.map((c) => c.index)).toEqual([1, 2, 3, 4, 5]);
  });
});

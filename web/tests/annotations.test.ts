// Phase 4 "Done when": review choices save to human_verified.jsonl (validated, one line each).
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { type Annotation, checkAnnotation } from "../src/app/annotation";
import { appendAnnotation } from "../src/app/annotation-store";

const good: Annotation = {
  version: 1, clipId: "28965772b6af2cb6", closeUpIndex: 2, evidenceIds: ["ev_15"], freezeS: 106.8,
  decision: "reject", nudgeFrames: -5, region: "upper_body", cue: "open_hands", createdAt: "2026-12-13T21:00:00.000Z",
};

describe("review annotations", () => {
  it("accepts a valid review and rejects malformed ones", () => {
    expect(checkAnnotation(good)).toBeNull();
    expect(checkAnnotation({ ...good, decision: "maybe" })).toMatch(/decision/);
    expect(checkAnnotation({ ...good, clipId: "../../etc" })).toMatch(/clipId/);
    expect(checkAnnotation({ ...good, evidenceIds: ["x"] })).toMatch(/evidenceIds/);
    expect(checkAnnotation({ ...good, region: "hands" })).toMatch(/region/);
    expect(checkAnnotation({ ...good, extra: 1 })).toMatch(/unknown fields/);
    expect(checkAnnotation({ ...good, nudgeFrames: 1.5 })).toMatch(/nudgeFrames/);
  });

  it("appends exactly one JSON line per valid post and nothing for invalid ones", () => {
    const path = join(mkdtempSync(join(tmpdir(), "scope-")), "data", "human_verified.jsonl");
    expect(appendAnnotation(path, JSON.stringify(good)).status).toBe(201);
    expect(appendAnnotation(path, "{not json").status).toBe(400);
    expect(appendAnnotation(path, JSON.stringify({ ...good, decision: "x" })).status).toBe(400);
    expect(appendAnnotation(path, JSON.stringify({ ...good, decision: "approve", nudgeFrames: 5 })).status).toBe(201);
    const lines = readFileSync(path, "utf8").trim().split("\n").map((l) => JSON.parse(l) as Annotation);
    expect(lines.map((l) => l.decision)).toEqual(["reject", "approve"]);
    expect(lines[1]?.nudgeFrames).toBe(5);
  });
});

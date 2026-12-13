// One review choice, as stored in data/annotations/human_verified.jsonl. Shared by the review bar and the
// dev-server writer, which validates every line before appending it (pipeline: scope/annotations.py).
import type { CloseUp, EvidenceItem } from "../types/analysis";

export type Region = CloseUp["region"];
export type CueKind = EvidenceItem["cueKind"];

export const REGIONS: Region[] = ["forehead", "eyes", "mouth", "face", "upper_body"];
export const CUE_KINDS: CueKind[] = ["brow_raise", "head_tilt", "smile", "pitch_peak", "repetition", "pause", "hedge",
  "open_hands", "topic_shift"];

export interface Annotation {
  version: 1;
  clipId: string;
  closeUpIndex: number;
  evidenceIds: string[];
  freezeS: number;
  decision: "approve" | "reject";
  nudgeFrames: number;
  region: Region | null;
  cue: CueKind | null;
  createdAt: string;
}

/** Returns an error message, or null when the value is a valid Annotation. */
export function checkAnnotation(x: unknown): string | null {
  if (typeof x !== "object" || x === null) return "not an object";
  const a = x as Record<string, unknown>;
  const keys = ["version", "clipId", "closeUpIndex", "evidenceIds", "freezeS", "decision", "nudgeFrames", "region",
    "cue", "createdAt"];
  const extra = Object.keys(a).filter((k) => !keys.includes(k));
  if (extra.length) return `unknown fields: ${extra.join(", ")}`;
  if (a.version !== 1) return "version must be 1";
  if (typeof a.clipId !== "string" || !/^[0-9a-f]{16}$/.test(a.clipId)) return "clipId must be a 16-hex clip id";
  if (!Number.isInteger(a.closeUpIndex) || (a.closeUpIndex as number) < 1) return "closeUpIndex must be >= 1";
  if (!Array.isArray(a.evidenceIds) || !a.evidenceIds.every((i) => typeof i === "string" && /^ev_\d{2,}$/.test(i))) {
    return "evidenceIds must be ev_NN ids";
  }
  if (typeof a.freezeS !== "number" || !(a.freezeS >= 0)) return "freezeS must be a number >= 0";
  if (a.decision !== "approve" && a.decision !== "reject") return "decision must be approve or reject";
  if (!Number.isInteger(a.nudgeFrames) || Math.abs(a.nudgeFrames as number) > 250) return "nudgeFrames out of range";
  if (a.region !== null && !REGIONS.includes(a.region as Region)) return "unknown region";
  if (a.cue !== null && !CUE_KINDS.includes(a.cue as CueKind)) return "unknown cue";
  if (typeof a.createdAt !== "string" || Number.isNaN(Date.parse(a.createdAt))) return "createdAt must be ISO time";
  return null;
}

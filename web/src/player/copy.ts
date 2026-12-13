// Fixed UI copy: the only place on-screen words that are not generated live.
// The banned-word check applies to generated text only; this file is written by people and is never
// reachable by the editorial model. The pronoun comes from analysis.guest.pronoun.
import type { Guest } from "../types/analysis";

type Pronoun = Guest["pronoun"];

const P: Record<Pronoun, { subj: string; poss: string; did: string; does: string }> = {
  he: { subj: "he", poss: "his", did: "Did he", does: "Does he" },
  she: { subj: "she", poss: "her", did: "Did she", does: "Does she" },
  they: { subj: "they", poss: "their", did: "Did they", does: "Do they" },
};

const cap = (s: string): string => s.charAt(0).toUpperCase() + s.slice(1);

export const COPY = {
  appName: "Interview Scope",
  truthLabel: "TRUTHFULNESS",
  verdict: "Inconclusive",
  badge: { guest: "GUEST SPEAKING", pause: "PAUSE", cutaway: "CUTAWAY", slow: "SLOW", freeze: "FREEZE FRAME" },
  mouth: "MOUTH",
  pitchPanel: "VOICE PITCH",
  pitchMedian: "median",
  vs: "vs.",
  level: "Level",
  noTurn: "No active turn",
  unvoiced: "…",
  facePanel: "FACE TRACKING",
  opticalFlow: "Optical flow",
  lensTilt: "Lens tilt",
  mouthMotion: "Mouth",
  timeline: "Answer audio",
  closeUps: "CLOSE-UPS",
  quietRule: (dbfs: number, minS: number): string =>
    `Quiet intervals: below ${dbfs.toFixed(0).replace("-", "−")} dBFS for at least ${minS} s`,
  closeUp: "CLOSE-UP",
  of: "OF",
  observation: "OBSERVATION",
  possibleMeaning: "POSSIBLE MEANING",
  crop: "CROP",
  widerView: "WIDER VIEW",
  interpolated: "INTERPOLATED",
  cannotTell: (p: Pronoun): string => `These cues cannot tell us if ${P[p].subj} lied.`,
  resumesIn: (s: number): string => `Interview resumes in ${s.toFixed(1)} s`,
  finalResult: "FINAL RESULT",
  didLie: (p: Pronoun): string => `${P[p].did} lie?`,
  lieExplanation: (p: Pronoun): string =>
    `${cap(P[p].poss)} voice and facial expressions can't tell us whether ${P[p].subj} lied.`,
  answerAt: "ANSWER",
  inWords: (p: Pronoun): string => `IN ${P[p].poss.toUpperCase()} WORDS`,
  noLandmarks: "Face not tracked",
  chart: {
    audioLevel: ["AUDIO LEVEL", "smoothed mono level, dBFS"],
    lensTilt: ["LENS TILT", "clockwise rotation (0–30°)"],
    lensTiltCcw: ["LENS TILT", "counterclockwise rotation (0–30°)"],
    mouthMotion: ["MOUTH MOTION", "pixels per frame (0–5)"],
    auIntensity: ["ACTION UNIT", "intensity (0–5)"],
  },
} as const;

export const CATEGORY_LABEL: Record<string, string> = {
  OPENING_WORDS: "OPENING WORDS",
  TOPIC: "TOPIC",
  FACIAL_MOVEMENT: "FACIAL MOVEMENT",
  REPETITION: "REPETITION",
  WORD_CHOICE: "WORD CHOICE",
  QUALIFICATION: "QUALIFICATION",
  PAUSE: "PAUSE",
  CLOSING_POSITION: "CLOSING POSITION",
};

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
  // --- transparency extras (config transparency.*, analyze --transparency); off in the reel ---
  plusMinus: (v: number, digits: number, unit: string): string => `±${v.toFixed(digits)}${unit}`,
  range: (lo: number, hi: number, unit: string, ci: number): string =>
    `${Math.round(ci * 100)}% range ${lo.toFixed(1)}–${hi.toFixed(1)}${unit}`,
  baseRate: (n: number, perMin: number | undefined): string =>
    n <= 1 ? "only one in clip" : `1 of ${n}${perMin === undefined ? "" : ` · ${perMin.toFixed(1)}/min`}`,
  about: {
    title: "ABOUT THESE NUMBERS",
    intro: "What each readout measures, and how sure it is in this clip.",
    pitchLabel: "VOICE PITCH",
    pitchWhat: (tracker: string, cross: string): string =>
      `Measured with ${tracker}, then checked against a second, independent tracker (${cross}).`,
    pitchSure: (within: number, agree: number, frames: number, diffHz: number): string =>
      `They agree within ${within}% on ${agree.toFixed(1)}% of ${frames.toLocaleString("en-US")} voiced frames; ` +
      `median gap ${diffHz.toFixed(1)} Hz. The ± beside the readout is that gap at that moment.`,
    pitchBaseline: (p: Pronoun, med: number, lo: number, hi: number, ci: number): string =>
      `${cap(P[p].poss)} median pitch ${Math.round(med)} Hz (${Math.round(ci * 100)}% interval ` +
      `${lo.toFixed(1)}–${hi.toFixed(1)} Hz).`,
    tiltLabel: "LENS TILT",
    tiltWhat: "Angle of the line between the eye centres in the flat picture, not the head's 3-D roll.",
    tiltSure: (unc: number, pct: number, deg: number): string =>
      `Typical frame-to-frame scatter ±${unc.toFixed(2)}°. The head is turned more than ${deg}° in ` +
      `${pct.toFixed(0)}% of face frames, where flat-picture angles read smaller.`,
    mouthLabel: "MOUTH MOTION",
    mouthWhat: "Optical flow inside the mouth box, in pixels per frame. It grows with camera distance and " +
      "resolution, so it only compares moments within this clip.",
    mouthSure: (unc: number): string => `Typical frame-to-frame scatter ±${unc.toFixed(2)} px/frame.`,
    browLabel: "BROW RAISE",
    browWhat: (p: Pronoun): string =>
      `Score against ${P[p].poss} own median, in standard deviations of ${P[p].poss} brow score.`,
    browSure: (ci: number): string =>
      `Close-ups show a ${Math.round(ci * 100)}% range: how far the score moves when the baseline is drawn ` +
      "from other stretches of the interview.",
    commonLabel: "HOW COMMON",
    commonWhat: (p: Pronoun, minutes: number): string =>
      `In ${minutes.toFixed(1)} minutes of ${P[p].poss} speech the rules found:`,
    commonShown: (n: number): string =>
      `The close-ups show ${n} of them. "1 of N" on a card counts moments of the same kind in this clip.`,
    limitsLabel: "WHAT THIS CANNOT DO",
    limits: "These numbers describe what changed, not why. None of these cues has been shown to tell " +
      "whether someone lied.",
  },
  kindPlural: {
    brow_raise: "brow raises",
    head_tilt: "head tilts",
    smile: "smiles",
    pitch_peak: "pitch peaks",
    repetition: "repeated phrases",
    pause: "pauses",
    hedge: "qualifiers",
    open_hands: "open-palm gestures",
    topic_shift: "topic shifts",
  } as Record<string, string>,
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

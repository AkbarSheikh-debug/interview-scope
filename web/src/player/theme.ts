// Design tokens sampled from the reel, and the 16:9 layout in design pixels.
export const T = {
  bg: "#181B1F",
  panel: "#101B1F",
  panelEdge: "#22303A",
  accent: "#A9D952",
  alert: "#D68D6E",
  track: "#5FC8BE",
  text: "#F2F4F5",
  textMuted: "#8C969E",
  sans: "Inter, 'Segoe UI', system-ui, sans-serif",
  mono: "'JetBrains Mono', 'Cascadia Mono', Consolas, monospace",
} as const;

export { L } from "./layout";

export const monoLabel = {
  fontFamily: T.mono,
  textTransform: "uppercase",
  letterSpacing: "0.14em",
  fontSize: 15,
  color: T.accent,
} as const;

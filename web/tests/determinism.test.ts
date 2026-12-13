// Determinism rule: web/src/player is a pure function of
// (analysis, tracks, outputTime). This lint fails the build if a stateful animation source appears there.
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const PLAYER = resolve(import.meta.dirname, "../src/player");

const FORBIDDEN: [RegExp, string][] = [
  [/\brequestAnimationFrame\b/, "requestAnimationFrame"],
  [/\bsetInterval\b|\bsetTimeout\b/, "timers"],
  [/\bDate\.now\b|\bperformance\.now\b|\bnew Date\(/, "wall-clock time"],
  [/\bMath\.random\b/, "randomness"],
  [/\buseState\b|\buseReducer\b|\buseEffect\b|\buseLayoutEffect\b/, "stateful hooks"],
  [/\btransition\s*:|\btransition[A-Z]\w*\s*:|\banimation\s*:|@keyframes/, "CSS transitions/animations"],
  [/\.animate\(/, "Web Animations API"],
];

function sourceFiles(dir: string): string[] {
  if (!existsSync(dir)) return [];
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return sourceFiles(p);
    return /\.(tsx?|css)$/.test(name) && !/\.test\.tsx?$/.test(name) ? [p] : [];
  });
}

describe("determinism lint for web/src/player", () => {
  it("contains no stateful animation sources", () => {
    const hits: string[] = [];
    for (const file of sourceFiles(PLAYER)) {
      const text = readFileSync(file, "utf8");
      for (const [re, what] of FORBIDDEN) {
        if (re.test(text)) hits.push(`${relative(PLAYER, file)}: ${what}`);
      }
    }
    expect(hits).toEqual([]);
  });

  it("would catch a violation", () => {
    const bad = "const id = requestAnimationFrame(tick); const [x, setX] = useState(0);";
    const caught = FORBIDDEN.filter(([re]) => re.test(bad)).map(([, w]) => w);
    expect(caught).toEqual(["requestAnimationFrame", "stateful hooks"]);
  });
});

// Phase 6 "Done when" (part): all text stays inside the safe zones of both export frames.
// Opens the bare export frame (?export=wide|vertical, the same component Remotion renders) at its design size,
// visits live times, every close-up while slowing and frozen, the CUTAWAY hold and the final screen, and measures
// every rendered text run: each must sit at least `--margin` px (default 64, config export.safe_margin_px) inside
// the frame edges.
// Usage: node scripts/safezone-check.mjs <clip-id> [--margin 64]   (needs `npm run dev` on :5173)
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import puppeteer from "puppeteer-core";

const REPO = resolve(import.meta.dirname, "../..");
const clip = process.argv[2];
if (!clip) throw new Error("usage: node scripts/safezone-check.mjs <clip-id> [--margin 64]");
const mi = process.argv.indexOf("--margin");
const MARGIN = mi > 0 ? Number(process.argv[mi + 1]) : 64;
const a = JSON.parse(readFileSync(join(REPO, "out", clip, "analysis.json"), "utf8"));
const CHROME = [process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome"].find((p) => p && existsSync(p));
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true });
const shots = join(REPO, "debug", clip, "export");
mkdirSync(shots, { recursive: true });

let failures = 0;
for (const [layout, W, H] of [["wide", 1920, 1080], ["vertical", 1080, 1920]]) {
  const page = await browser.newPage();
  await page.setViewport({ width: W, height: H });
  await page.goto(`http://localhost:5173/?clip=${clip}&export=${layout}`, { waitUntil: "networkidle2" });
  await page.waitForFunction(() => !!window.__scope, { timeout: 30000 });
  const segs = await page.evaluate(() => window.__scope.segments());
  const probes = [];
  for (const s of segs) {
    const d = s.out1 - s.out0;
    if (s.mode === "LIVE") probes.push([`live_${s.src0.toFixed(0)}`, s.out0 + d * 0.5]);
    if (s.mode === "SLOWING") probes.push([`closeup${s.closeUp}_slowing`, s.out0 + d * 0.6]);
    if (s.mode === "FREEZE") probes.push([`closeup${s.closeUp}_freeze`, s.out0 + Math.min(d - 0.1, 1.5)]);
    if (s.mode === "FINAL") probes.push(["final_cutaway", s.out0 + 0.1], ["final", s.out1 - 0.3]);
    if (s.mode === "ABOUT") probes.push(["about", s.out1 - 0.3]);
  }
  for (const [name, out] of probes) {
    await page.evaluate((x) => window.__scope.seekOut(x), out);
    await page.waitForFunction(() => window.__scope.settled(), { timeout: 30000 });
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    const res = await page.evaluate((m) => {
      const frame = document.querySelector("[data-export]").getBoundingClientRect();
      const bad = [];
      let n = 0;
      const walk = document.createTreeWalker(document.querySelector("[data-export]"), NodeFilter.SHOW_TEXT);
      for (let node = walk.nextNode(); node; node = walk.nextNode()) {
        if (!node.textContent.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        for (const r of range.getClientRects()) {
          if (r.width < 1 || r.height < 1) continue;
          n += 1;
          const x0 = r.left - frame.left;
          const y0 = r.top - frame.top;
          const x1 = r.right - frame.left;
          const y1 = r.bottom - frame.top;
          // text clipped away by an overflow:hidden ancestor (e.g. subtitles past the stage edge) is not shown
          let el = node.parentElement;
          let clipped = false;
          while (el && !el.dataset.export) {
            const cs = getComputedStyle(el);
            if (cs.overflow === "hidden") {
              const b = el.getBoundingClientRect();
              if (r.right <= b.left || r.left >= b.right || r.bottom <= b.top || r.top >= b.bottom) clipped = true;
            }
            el = el.parentElement;
          }
          if (clipped) continue;
          if (x0 < m - 0.5 || y0 < m - 0.5 || x1 > frame.width - m + 0.5 || y1 > frame.height - m + 0.5) {
            bad.push(`"${node.textContent.trim().slice(0, 30)}" [${x0.toFixed(0)},${y0.toFixed(0)},${x1.toFixed(0)},${y1.toFixed(0)}]`);
          }
        }
      }
      return { n, bad, mode: document.querySelector("[data-mode]")?.dataset.mode };
    }, MARGIN);
    await page.screenshot({ path: join(shots, `${layout}_${name}.png`) });
    const ok = res.bad.length === 0 && res.n > 5;
    if (!ok) failures += 1;
    console.log(`${ok ? "ok  " : "FAIL"} ${layout} ${name} (${res.mode}): ${res.n} text runs` +
      (res.bad.length ? `, outside the ${MARGIN} px safe zone: ${res.bad.slice(0, 6).join("; ")}` : ""));
  }
  await page.close();
}
await browser.close();
console.log(failures ? `${failures} frame(s) with text outside the safe zone` : "all text inside the safe zones",
  `; screenshots in debug/${clip}/export/`);
process.exit(failures ? 1 : 0);

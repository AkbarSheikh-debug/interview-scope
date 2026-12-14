// Phase 4 "Done when": scrubbing updates every panel to the right frame (live screen; times are source times).
// Drives the dev player in the installed Chrome, jumps to times out of order, waits until the video frame is on
// screen, then checks each panel against values computed here straight from analysis.json and tracks.f32.
// Usage: node scripts/scrub-check.mjs <clip-id> [t1 t2 ...]   (needs `npm run dev` on :5173)
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import puppeteer from "puppeteer-core";

const REPO = resolve(import.meta.dirname, "../..");
const clip = process.argv[2];
if (!clip) throw new Error("usage: node scripts/scrub-check.mjs <clip-id> [times...]");
const base = join(REPO, "out", clip);
const a = JSON.parse(readFileSync(join(base, "analysis.json"), "utf8"));
const raw = readFileSync(join(base, "tracks.f32"));
const data = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
const nf = a.tracksMeta.numFrames;
const ch = (name, f) => data[a.tracksMeta.channelNames.indexOf(name) * nf + f];
const dur = a.source.durationS;
const times = process.argv.slice(3).map(Number);
// live times only (close-up screens are covered by scripts/closeup-check.mjs): just before each close-up starts
if (!times.length) times.push(dur * 0.7, dur * 0.1, dur * 0.45, ...a.closeUps.map((c) => Math.max(0, c.atS - 0.6)), dur * 0.95);

const fmtTime = (t) => {
  const m = Math.floor(t / 60);
  return `${String(m).padStart(2, "0")}:${(t - m * 60).toFixed(2).padStart(5, "0")}`;
};
const signed = (v) => (Math.round(v) > 0 ? `+${Math.abs(Math.round(v))}` : Math.round(v) < 0 ? `−${Math.abs(Math.round(v))}` : "0");

const CHROME = [process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome"].find((p) => p && existsSync(p));
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true, args: ["--autoplay-policy=no-user-gesture-required"] });
const page = await browser.newPage();
await page.setViewport({ width: 1640, height: 1000 });
await page.goto(`http://localhost:5173/?clip=${clip}`, { waitUntil: "networkidle2" });
await page.waitForFunction(() => !!window.__scope, { timeout: 30000 });
const shots = join(REPO, "debug", clip, "scrub");
mkdirSync(shots, { recursive: true });

let failures = 0;
for (const t0 of times) {
  const f = Math.round(t0 * a.source.fps);
  const t = f / a.source.fps;
  await page.evaluate((x) => window.__scope.seek(x), t);
  await page.waitForFunction((x) => window.__scope.settled(x), { timeout: 30000 }, t);
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const got = await page.evaluate(() => {
    const q = (k) => document.querySelector(`[data-k="${k}"]`)?.textContent ?? null;
    const tiles = [...document.querySelectorAll("canvas")].map((c) => {
      const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      let s = 0;
      for (let i = 0; i < d.length; i += 4 * 97) s += d[i] + d[i + 1] + d[i + 2];
      return s;
    });
    return { time: q("time"), event: q("event-title"), pitch: q("pitch-hz"), tilt: q("Lens tilt"), tiles };
  });
  const ev = [...a.events].filter((e) => e.atS <= t + 1e-6).pop();
  const tilt = ch("disp_tilt_deg", f);
  // with transparency.showUncertainty the tile adds the local scatter, "±0.4"
  const unc = a.transparency?.showUncertainty && a.tracksMeta.channelNames.includes("disp_tilt_unc_deg")
    ? ch("disp_tilt_unc_deg", f) : Number.NaN;
  const want = {
    time: `${fmtTime(t)} / ${fmtTime(dur)}`,
    event: ev ? ev.title : null,
    tilt: Number.isNaN(tilt) ? "–" : `${signed(tilt)}°${Number.isNaN(unc) ? "" : ` ±${unc.toFixed(1)}`}`,
  };
  const errs = [];
  if (got.time?.replace(/\s+/g, " ").trim() !== want.time) errs.push(`time ${got.time} != ${want.time}`);
  if ((got.event ?? null) !== want.event) errs.push(`event ${got.event} != ${want.event}`);
  // tilt is interpolated between frames; at an exact frame time it equals the frame value
  if (got.tilt !== want.tilt) errs.push(`tilt ${got.tilt} != ${want.tilt}`);
  if (!Number.isNaN(tilt) && got.tiles.some((s) => s === 0)) errs.push("a face tile is black");
  const shot = join(shots, `t_${t.toFixed(2)}.png`);
  await page.screenshot({ path: shot });
  console.log(`${errs.length ? "FAIL" : "ok  "} t=${t.toFixed(2)} ${JSON.stringify(got)}${errs.length ? `  <- ${errs.join("; ")}` : ""}`);
  failures += errs.length ? 1 : 0;
}
// Review mode: clicking Reject on close-up 1 posts one annotation for it (answered here, so the real
// human_verified.jsonl is untouched; the writer itself is covered by tests/annotations.test.ts).
const review = await browser.newPage();
await review.setViewport({ width: 1640, height: 1400 });
await review.setRequestInterception(true);
let posted = null;
review.on("request", (req) => {
  if (req.url().endsWith("/api/annotations") && req.method() === "POST") {
    posted = JSON.parse(req.postData() ?? "null");
    return req.respond({ status: 201, body: "saved" });
  }
  return req.continue();
});
await review.goto(`http://localhost:5173/?clip=${clip}&mode=train`, { waitUntil: "networkidle2" });
await review.waitForFunction(() => [...document.querySelectorAll("button")].some((b) => b.textContent === "Reject"));
await review.evaluate(() => [...document.querySelectorAll("button")].find((b) => b.textContent === "Reject").click());
await review.waitForFunction(() => document.body.textContent.includes("saved: reject"), { timeout: 10000 });
const c1 = a.closeUps[0];
const reviewOk = posted && posted.decision === "reject" && posted.clipId === clip && posted.closeUpIndex === 1
  && JSON.stringify(posted.evidenceIds) === JSON.stringify(c1.evidenceIds) && posted.freezeS === c1.freezeS;
console.log(`${reviewOk ? "ok  " : "FAIL"} review mode posted ${JSON.stringify(posted)}`);
await review.screenshot({ path: join(shots, "review_mode.png"), fullPage: true });
if (!reviewOk) failures += 1;

await browser.close();
console.log(`${times.length - failures}/${times.length} positions correct; screenshots in debug/${clip}/scrub/`);
process.exit(failures ? 1 : 0);

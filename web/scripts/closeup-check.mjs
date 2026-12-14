// Phase 5 "Done when": all close-ups play in order with the right crop badges, and overlays sit within 3 px of the
// landmarks on the zoomed face; the final screen shows the fixed verdict.
// 1. Plays the dev player through each close-up in real time (headless Chrome), sampling the edit state: the mode
//    sequence must be LIVE -> SLOWING -> FREEZE -> RESUME -> LIVE, the slow badge and crop badge must match the
//    close-up, and the stage video must sit on the freeze frame during FREEZE.
// 2. At each fully drawn freeze, maps every overlay vertex from the screen back into source pixels through the
//    freeze still's on-screen rectangle and compares it with the landmark polyline in analysis.json: the error is
//    reported in zoomed design pixels (1920-wide frame) and must stay under 3 px.
// 3. Checks the CUTAWAY hold and the final result screen.
// 4. With transparency.showAboutScreen: the "About these numbers" screen and its numbers.
// Usage: node scripts/closeup-check.mjs <clip-id>   (needs `npm run dev` on :5173). Screenshots: debug/<clip>/closeups/
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import puppeteer from "puppeteer-core";

const REPO = resolve(import.meta.dirname, "../..");
const clip = process.argv[2];
if (!clip) throw new Error("usage: node scripts/closeup-check.mjs <clip-id>");
const a = JSON.parse(readFileSync(join(REPO, "out", clip, "analysis.json"), "utf8"));
const STAGE_W = Math.round(1920 * 0.62);
const MAX_ERR_PX = 3;

const CHROME = [process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome"].find((p) => p && existsSync(p));
const browser = await puppeteer.launch({ executablePath: CHROME, headless: true,
  args: ["--autoplay-policy=no-user-gesture-required"] });
const page = await browser.newPage();
await page.setViewport({ width: 1640, height: 1000 });
await page.goto(`http://localhost:5173/?clip=${clip}`, { waitUntil: "networkidle2" });
await page.waitForFunction(() => !!window.__scope, { timeout: 30000 });
const shots = join(REPO, "debug", clip, "closeups");
mkdirSync(shots, { recursive: true });

const segs = await page.evaluate(() => window.__scope.segments());
const settle = async () => {
  await page.waitForFunction(() => window.__scope.settled(), { timeout: 30000 });
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
};
const text = (k) => page.evaluate((key) => document.querySelector(`[data-k="${key}"]`)?.textContent ?? null, k);
let failures = 0;
const report = (ok, msg) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${msg}`);
  if (!ok) failures += 1;
};

// order: close-ups appear on the output timeline in index order and in source-time order
const order = segs.filter((s) => s.mode === "FREEZE").map((s) => s.closeUp);
report(JSON.stringify(order) === JSON.stringify(a.closeUps.map((c) => c.index)) &&
  a.closeUps.every((c, i) => i === 0 || c.freezeS > a.closeUps[i - 1].freezeS), `close-up order ${JSON.stringify(order)}`);

for (const c of a.closeUps) {
  const n = a.closeUps.length;
  const zoom = `${(a.source.height / c.cropBox[3]).toFixed(1)}× CROP`;
  const slow = `SLOW 1/${Math.round(1 / c.slowRate)}×`;
  const progress = `CLOSE-UP / ${String(c.index).padStart(2, "0")} OF ${String(n).padStart(2, "0")}`;
  const mine = segs.filter((s) => s.closeUp === c.index);
  const first = mine[0];
  const freeze = mine.find((s) => s.mode === "FREEZE");
  const resume = mine.find((s) => s.mode === "RESUME");

  // 1. play through it in real time
  await page.evaluate((x) => window.__scope.seekOut(x), Math.max(0, first.out0 - 0.8));
  await settle();
  await page.evaluate(() => window.__scope.play());
  const modes = [];
  const seen = { slowBadge: false, crop: new Set(), progress: new Set(), freezeVideo: [], interp: 0, interpFrames: new Set(),
    interpOutside: 0 };
  const deadline = Date.now() + (resume.out1 - first.out0 + 6) * 1000;
  while (Date.now() < deadline) {
    const s = await page.evaluate(() => ({ ...window.__scope.state(),
      badge: document.querySelector('[data-layer="closeup"] [data-k="badge"]')?.textContent ?? null,
      crop: document.querySelector('[data-k="crop"]')?.textContent ?? null,
      progress: document.querySelector('[data-k="progress"]')?.textContent?.replace(/\s+/g, " ").trim() ?? null,
      interp: document.querySelector('[data-k="interpolated"]')?.textContent ?? null,
      slowImg: [...document.images].map((i) => i.src).find((u) => /\/slowmo\/\d+\/f\d+\.jpg$/.test(u)) ?? null }));
    if (modes[modes.length - 1] !== s.mode) modes.push(s.mode);
    if (s.mode === "SLOWING" && s.badge === slow) seen.slowBadge = true;
    if (s.crop) seen.crop.add(s.crop);
    if (s.progress) seen.progress.add(s.progress);
    if (s.mode === "FREEZE" && s.videoTime !== null) seen.freezeVideo.push(Math.abs(s.videoTime - c.freezeS));
    // full profile: interpolated frames and their tag during SLOWING only, never on the freeze
    if (s.mode === "SLOWING" && s.interp === "INTERPOLATED" && s.slowImg) {
      seen.interp++;
      seen.interpFrames.add(s.slowImg);
    }
    if (s.mode !== "SLOWING" && (s.interp || s.slowImg)) seen.interpOutside++;
    if (s.out > resume.out1 + 0.4) break;
    await new Promise((r) => setTimeout(r, 60));
  }
  await page.evaluate(() => window.__scope.pause());
  const wantModes = ["LIVE", "SLOWING", "FREEZE", "RESUME", "LIVE"];
  const modeOk = JSON.stringify(modes) === JSON.stringify(wantModes);
  const interpOk = c.slowClip ? seen.interp > 0 && seen.interpFrames.size > 1 && seen.interpOutside === 0
    : seen.interp === 0 && seen.interpOutside === 0;
  const freezeOk = seen.freezeVideo.length > 0 && Math.max(...seen.freezeVideo.slice(2)) < 0.03;
  // the crop badge counts up while the crop zooms in (the reel's "3.6× to 5.5×") and reads the full zoom at the freeze
  const crops = [...seen.crop].map((x) => parseFloat(x));
  const peak = crops.indexOf(Math.max(...crops));
  const rising = crops.slice(0, peak + 1).every((v, i) => i === 0 || v >= crops[i - 1]);
  report(modeOk && seen.slowBadge && seen.crop.has(zoom) && Math.max(...crops) === parseFloat(zoom) && rising
    && seen.progress.has(progress)
    && freezeOk && interpOk, `close-up ${c.index} played: modes ${modes.join(">")}, ${slow} seen=${seen.slowBadge}, ` +
    `crop ${[...seen.crop].join("|")} (want ${zoom}), ${[...seen.progress].join("|")}, ` +
    `video on freeze frame=${freezeOk}` +
    (c.slowClip ? `, INTERPOLATED ${seen.interpFrames.size} frames seen, outside SLOWING ${seen.interpOutside}` : ""));

  // 2. fully drawn freeze: overlay vs the freeze still
  await page.evaluate((x) => window.__scope.seekOut(x), freeze.out0 + a.timing.overlayDrawS + 0.5);
  await settle();
  const geo = await page.evaluate((img) => {
    const still = [...document.images].filter((i) => i.src.endsWith(img))
      .sort((p, q) => q.getBoundingClientRect().width - p.getBoundingClientRect().width)[0];
    const svg = document.querySelector('[data-k="overlay"]');
    const r = still?.getBoundingClientRect();
    const sr = svg?.getBoundingClientRect();
    const lines = svg ? [...svg.querySelectorAll("polyline")].map((p) => p.getAttribute("points").trim().split(/\s+/)
      .map((xy) => xy.split(",").map(Number))) : [];
    return { img: r && { x: r.left, y: r.top, w: r.width, h: r.height, natural: still.naturalWidth },
      svg: sr && { x: sr.left, y: sr.top, w: sr.width }, lines };
  }, c.freezeImage);
  const card = { title: await text("closeup-title"), metric: await text("metric"), countdown: await text("countdown"),
    badge: await page.evaluate(() => document.querySelector('[data-layer="closeup"] [data-k="badge"]')?.textContent) };
  let maxErr = 0;
  if (c.overlay.kind !== "none") {
    if (!geo.img || !geo.svg || geo.lines.length !== c.overlay.polylines.length) {
      maxErr = Infinity;
    } else {
      const designScale = geo.svg.w / STAGE_W; // screen px per design px
      const srcPerScreen = a.source.width / geo.img.w;
      const zoomedPerSrc = STAGE_W / c.cropBox[2]; // design px per source px at full crop
      c.overlay.polylines.forEach((line, i) => {
        line.forEach((p, k) => {
          const [dx, dy] = geo.lines[i][k];
          const sx = (geo.svg.x + dx * designScale - geo.img.x) * srcPerScreen;
          const sy = (geo.svg.y + dy * designScale - geo.img.y) * srcPerScreen;
          maxErr = Math.max(maxErr, Math.hypot(sx - p[0], sy - p[1]) * zoomedPerSrc);
        });
      });
    }
  }
  const imgOk = !!geo.img && geo.img.natural === a.source.width;
  report(maxErr < MAX_ERR_PX && imgOk && card.title === c.title && card.metric === c.metric.value &&
    card.badge === "FREEZE FRAME" && /resumes in \d/.test(card.countdown ?? ""),
  `close-up ${c.index} freeze: ${c.overlay.kind} max error ${maxErr.toFixed(2)} px (zoomed), still ` +
    `${geo.img?.natural}px, title "${card.title}", metric "${card.metric}", ${card.badge}, "${card.countdown}"`);
  await page.screenshot({ path: join(shots, `${String(c.index).padStart(2, "0")}_freeze.png`) });
  await page.evaluate((x) => window.__scope.seekOut(x), first.out0 + (freeze.out0 - first.out0) * 0.6);
  await settle();
  await page.screenshot({ path: join(shots, `${String(c.index).padStart(2, "0")}_slowing.png`) });
}

// 3. CUTAWAY hold, then the final result
const fin = segs.find((s) => s.mode === "FINAL");
await page.evaluate((x) => window.__scope.seekOut(x), fin.out0 + 0.1);
await settle();
const cut = await page.evaluate(() => document.querySelector('[data-layer="live"] [data-k="badge"]')?.textContent);
await page.screenshot({ path: join(shots, "final_cutaway.png") });
report(cut === "CUTAWAY", `final hold badge ${cut}`);
await page.evaluate((x) => window.__scope.seekOut(x), fin.out1 - 0.5);
await settle();
const f = await page.evaluate(() => {
  const q = (k) => document.querySelector(`[data-k="${k}"]`)?.textContent ?? null;
  const img = [...document.querySelectorAll('[data-layer="final"] img')][0];
  let lum = 0;
  if (img) {
    const cv = document.createElement("canvas");
    cv.width = 64;
    cv.height = 64;
    const g = cv.getContext("2d");
    g.drawImage(img, 0, 0, 64, 64);
    const d = g.getImageData(0, 0, 64, 64).data;
    for (let i = 0; i < d.length; i += 4) lum += (d[i] + d[i + 1] + d[i + 2]) / 3;
    lum /= d.length / 4;
  }
  return { verdict: q("verdict"), stance: q("stance"), quote: q("pull-quote"), tag: q("answer-tag"),
    hasImg: !!img, lum, layers: [...document.querySelectorAll("[data-layer]")].map((e) => e.dataset.layer) };
});
const at = Math.floor(a.final.pullQuote.atS);
const tag = `ANSWER ${String(Math.floor(at / 60)).padStart(2, "0")}:${String(at % 60).padStart(2, "0")}`;
report(f.verdict === "Inconclusive" && f.stance === a.final.stanceAnswer && f.quote === `“${a.final.pullQuote.text}”`
  && f.tag === tag && f.hasImg && f.lum > 10 && JSON.stringify(f.layers) === '["final"]',
`final screen ${JSON.stringify(f)}`);
await page.screenshot({ path: join(shots, "final.png") });

// 4. "About these numbers" (only with transparency.showAboutScreen): six cells, numbers from analysis.transparency
const about = segs.find((s) => s.mode === "ABOUT");
if (a.transparency?.showAboutScreen) {
  report(!!about && about.out1 - about.out0 > a.transparency.aboutScreenS, `about segment ${JSON.stringify(about)}`);
  await page.evaluate((x) => window.__scope.seekOut(x), about.out1 - 0.3);
  await settle();
  const ab = await page.evaluate(() => ({
    cells: document.querySelectorAll('[data-layer="about"] [data-k^="about-"]').length,
    text: document.querySelector('[data-layer="about"]')?.textContent ?? "",
    layers: [...document.querySelectorAll("[data-layer]")].map((e) => e.dataset.layer),
  }));
  const tr = a.transparency;
  const want = [`${tr.pitch.agreePct.toFixed(1)}%`, `${tr.guestSpeechMin.toFixed(1)} minutes`];
  report(ab.cells === 6 && JSON.stringify(ab.layers) === '["about"]' && want.every((w) => ab.text.includes(w)),
    `about screen cells ${ab.cells} layers ${JSON.stringify(ab.layers)} missing ${want.filter((w) => !ab.text.includes(w))}`);
  await page.screenshot({ path: join(shots, "about.png") });
} else {
  report(!about, "no about screen without transparency.showAboutScreen");
}

await browser.close();
console.log(failures ? `${failures} check(s) failed` : "all close-up and final checks passed",
  `; screenshots in debug/${clip}/closeups/`);
process.exit(failures ? 1 : 0);

// Renders one composition of a clip bundle to a JPEG frame sequence with Remotion.
// `uv run scope render` calls this, then builds the audio track and encodes with NVENC or x264.
// Usage: node render/scripts/render.mjs --clip <id> --comp Wide|Vertical --out <frames-dir>
//          [--fps 0] [--concurrency N] [--frames a-b] [--jpeg-quality 92] [--video-start 0.0214]
import { cpus } from "node:os";
import { resolve } from "node:path";
import { bundle } from "@remotion/bundler";
import { ensureBrowser, renderFrames, selectComposition } from "@remotion/renderer";

const arg = (name, dflt) => {
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 ? process.argv[i + 1] : dflt;
};
const ROOT = resolve(import.meta.dirname, "..");
const clip = arg("clip");
const comp = arg("comp", "Wide");
const outDir = arg("out");
if (!clip || !outDir) throw new Error("usage: render.mjs --clip <id> --comp Wide|Vertical --out <dir>");
const fps = Number(arg("fps", "0"));
const concurrency = Number(arg("concurrency", "0")) || Math.max(1, Math.floor(cpus().length / 2));
const range = arg("frames");
const jpegQuality = Number(arg("jpeg-quality", "92"));
const frameRange = range ? range.split("-").map(Number) : null;

const t0 = Date.now();
await ensureBrowser();
const node = resolve(ROOT, "node_modules");
const serveUrl = await bundle({
  entryPoint: resolve(ROOT, "src/index.ts"),
  publicDir: resolve(ROOT, "public"),
  // the player lives in web/src; one React for both trees (web/node_modules has its own copy)
  webpackOverride: (config) => ({
    ...config,
    resolve: {
      ...config.resolve,
      alias: {
        ...(config.resolve?.alias ?? {}),
        react: resolve(node, "react"),
        "react-dom": resolve(node, "react-dom"),
        remotion: resolve(node, "remotion"),
      },
    },
  }),
});
const inputProps = { clip, fps, videoStartS: Number(arg("video-start", "0")) };
const composition = await selectComposition({ serveUrl, id: comp, inputProps });
console.log(`[render] ${comp} ${composition.width}x${composition.height} @ ${composition.fps} fps, ` +
  `${composition.durationInFrames} frames, concurrency ${concurrency}`);
let last = 0;
await renderFrames({
  composition,
  serveUrl,
  inputProps: composition.props,
  outputDir: resolve(outDir),
  imageFormat: "jpeg",
  jpegQuality,
  concurrency,
  frameRange: frameRange ? [frameRange[0], frameRange[1]] : null,
  timeoutInMilliseconds: 120000,
  onStart: () => undefined,
  onFrameUpdate: (done) => {
    const now = Date.now();
    if (now - last > 5000) {
      last = now;
      console.log(`[render] ${comp} ${done}/${composition.durationInFrames} frames`);
    }
  },
});
console.log(`[render] ${comp} done in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
console.log(JSON.stringify({ fps: composition.fps, frames: composition.durationInFrames, width: composition.width,
  height: composition.height }));

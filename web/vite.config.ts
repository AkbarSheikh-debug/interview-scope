/// <reference types="vitest/config" />
import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, normalize, resolve, sep } from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";
import { appendAnnotation } from "./src/app/annotation-store";

const REPO = resolve(import.meta.dirname, "..");
const TYPES: Record<string, string> = {
  ".json": "application/json",
  ".f32": "application/octet-stream",
  ".mp4": "video/mp4",
  ".png": "image/png",
  ".wav": "audio/wav",
};

/** Serve repo folders (fixtures/, out/) read-only at /<name>/, with byte ranges so <video> can seek. */
function serveRepoDirs(dirs: string[]): Plugin {
  return {
    name: "serve-repo-dirs",
    configureServer(server) {
      for (const dir of dirs) {
        const root = join(REPO, dir);
        server.middlewares.use(`/${dir}`, (req, res, next) => {
          const rel = normalize(decodeURIComponent((req.url ?? "/").split("?")[0] ?? "/"));
          const file = join(root, rel);
          if (!file.startsWith(root + sep) || !existsSync(file) || !statSync(file).isFile()) return next();
          const size = statSync(file).size;
          res.setHeader("Content-Type", TYPES[extname(file)] ?? "application/octet-stream");
          res.setHeader("Accept-Ranges", "bytes");
          const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? "");
          if (m && (m[1] || m[2])) {
            const start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]));
            const end = m[1] && m[2] ? Math.min(size - 1, Number(m[2])) : size - 1;
            if (start >= size || start > end) {
              res.statusCode = 416;
              res.setHeader("Content-Range", `bytes */${size}`);
              return res.end();
            }
            res.statusCode = 206;
            res.setHeader("Content-Range", `bytes ${start}-${end}/${size}`);
            res.setHeader("Content-Length", end - start + 1);
            return createReadStream(file, { start, end }).pipe(res);
          }
          res.setHeader("Content-Length", size);
          createReadStream(file).pipe(res);
        });
      }
    },
  };
}

/** paths.annotations from config.yaml (one line, so a regex is enough; no YAML parser in the web toolchain). */
function annotationsPath(): string {
  if (process.env.SCOPE_ANNOTATIONS) return resolve(process.env.SCOPE_ANNOTATIONS);
  const cfg = readFileSync(join(REPO, "config.yaml"), "utf8");
  const m = /^\s+annotations:\s*([^\s#]+)/m.exec(cfg);
  return join(REPO, m?.[1] ?? "data/annotations/human_verified.jsonl");
}

/** GET /api/clips lists out/ bundles; POST /api/annotations appends one validated review line. */
function api(): Plugin {
  return {
    name: "scope-api",
    configureServer(server) {
      server.middlewares.use("/api/clips", (_req, res) => {
        const out = join(REPO, "out");
        const clips = existsSync(out)
          ? readdirSync(out)
            .filter((d) => existsSync(join(out, d, "analysis.json")))
            .map((id) => {
              const a = JSON.parse(readFileSync(join(out, id, "analysis.json"), "utf8")) as { question: string };
              return { id, question: a.question };
            })
          : [];
        res.setHeader("Content-Type", "application/json");
        res.end(JSON.stringify(clips));
      });
      server.middlewares.use("/api/annotations", (req, res) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          return res.end("POST only");
        }
        let body = "";
        req.on("data", (c: Buffer) => {
          body += c.toString("utf8");
          if (body.length > 64_000) req.destroy();
        });
        req.on("end", () => {
          const r = appendAnnotation(annotationsPath(), body);
          res.statusCode = r.status;
          res.end(r.text);
        });
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), serveRepoDirs(["fixtures", "out"]), api()],
  server: { port: 5173 },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts", "tests/**/*.test.ts"],
  },
});

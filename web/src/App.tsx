// Web host: loads a clip bundle (out/<clip-id>/, ?clip=<id>), owns the output clock and the controls, and renders
// the pure player. In LIVE and SLOWING the <video> element is the clock (audio stays in sync, Revision 16); see
// app/clock.ts for the other edit-list modes. `t` here is always output time.
import { type ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { step } from "./app/clock";
import { HostMediaProvider, HostVideo } from "./app/HostMedia";
import { ReviewBar } from "./app/ReviewBar";
import { parseTracks, type Tracks } from "./lib/tracks";
import { fmtTime } from "./player/derive";
import { ExportFrame, type ExportLayout } from "./player/Export";
import { buildEditList, closeUpStart, outputForSource, stateAt, totalDuration } from "./player/editlist";
import { ALL_OVERLAYS, type Overlays } from "./player/Live";
import type { MediaSlots } from "./player/media";
import { Player, stageTime } from "./player/Player";
import { T } from "./player/theme";
import type { Analysis } from "./types/analysis";

const MEDIA: MediaSlots = { Video: HostVideo };

interface Loaded {
  id: string;
  base: string;
  analysis: Analysis;
  tracks: Tracks;
  video: string | null;
}

async function load(id: string | null): Promise<Loaded> {
  const base = id ? `/out/${id}` : "/fixtures/reel";
  const r = await fetch(`${base}/analysis.json`);
  if (!r.ok) throw new Error(`${base}/analysis.json: HTTP ${r.status}`);
  const analysis = (await r.json()) as Analysis;
  const buf = await (await fetch(`${base}/tracks.f32`)).arrayBuffer();
  return { id: id ?? "reel", base, analysis, tracks: parseTracks(buf, analysis.tracksMeta),
    video: id ? `${base}/${analysis.source.file}` : null };
}

function ClipPicker(): ReactNode {
  const [clips, setClips] = useState<{ id: string; question: string }[] | null>(null);
  useEffect(() => {
    fetch("/api/clips").then((r) => r.json()).then(setClips).catch(() => setClips([]));
  }, []);
  return (
    <main style={{ fontFamily: T.sans, color: T.text, background: T.bg, minHeight: "100vh", padding: 32 }}>
      <h1>Interview Scope</h1>
      <p style={{ color: T.textMuted }}>Clip bundles in out/ (run <code>uv run scope analyze CLIP --question …</code>):</p>
      <ul>
        {(clips ?? []).map((c) => (
          <li key={c.id}><a style={{ color: T.accent }} href={`?clip=${c.id}`}>{c.id}</a> · {c.question}
            {" "}(<a style={{ color: T.textMuted }} href={`?clip=${c.id}&mode=train`}>review</a>)</li>
        ))}
        <li><a style={{ color: T.accent }} href="?clip=reel">reel fixture</a> (no video)</li>
      </ul>
    </main>
  );
}

export function App(): ReactNode {
  const params = new URLSearchParams(window.location.search);
  const clipParam = params.get("clip");
  const train = params.get("mode") === "train";
  // ?export=wide|vertical shows the bare export frame at its design size (what Remotion renders)
  const exportParam = params.get("export");
  const exportLayout: ExportLayout | null = exportParam === "wide" || exportParam === "vertical" ? exportParam : null;
  const [state, setState] = useState<Loaded | string>("Loading…");
  const [t, setT] = useState(() => Number(params.get("t") ?? 0) || 0);
  const srcParam = params.get("src");
  const [playing, setPlaying] = useState(false);
  const [frameKey, setFrameKey] = useState(0);
  const [overlays, setOverlays] = useState<Overlays>(ALL_OVERLAYS);
  const [width, setWidth] = useState(() => Math.min(window.innerWidth - 32, 1600));
  const video = useRef<HTMLVideoElement | null>(null);
  const outRef = useRef(t);
  outRef.current = t;
  // Set synchronously by pause/seek so a display-frame tick queued before React re-renders cannot undo them.
  const playingRef = useRef(false);
  const loaded = typeof state === "string" ? null : state;
  const segs = useMemo(() => (loaded ? buildEditList(loaded.analysis) : []), [loaded]);
  const total = totalDuration(segs);

  // ?src=<seconds> opens at that source time shown live
  useEffect(() => {
    if (loaded && srcParam !== null) setT(outputForSource(segs, Number(srcParam) || 0));
  }, [loaded, segs, srcParam]);

  useEffect(() => {
    if (!clipParam) return;
    load(clipParam === "reel" ? null : clipParam).then(setState).catch((e: unknown) => setState(String(e)));
  }, [clipParam]);

  // Interpolated slow-motion frames (full profile) are swapped every output frame: decode them up front so the
  // stage never flashes the video underneath while one loads.
  useEffect(() => {
    if (!loaded) return;
    const urls = loaded.analysis.closeUps.flatMap((c) => [...(c.slowClip?.frames ?? []), ...(c.slowClip?.detail ?? [])]);
    const imgs = urls.map((u) => {
      const img = new Image();
      img.src = `${loaded.base}/${u}`;
      void img.decode().catch(() => undefined);
      return img;
    });
    return () => imgs.forEach((img) => { img.src = ""; });
  }, [loaded]);

  useEffect(() => {
    const onResize = () => setWidth(Math.min(window.innerWidth - 32, 1600));
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  // Output clock while playing (host only, never the player): app/clock.ts steps it once per display frame.
  useEffect(() => {
    if (!playing || !loaded) return;
    let id = 0;
    let last = performance.now();
    playingRef.current = true;
    const tick = (now: number) => {
      if (!playingRef.current) return;
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const out = step(loaded.analysis, segs, outRef.current, dt, loaded.video ? video.current : null);
      outRef.current = out;
      setT(out);
      setFrameKey((k) => k + 1);
      if (out >= total - 1e-6) {
        playingRef.current = false;
        video.current?.pause();
        setPlaying(false);
        return;
      }
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, loaded, segs, total]);

  // Repaint tiles when a seek lands while paused.
  useEffect(() => {
    const v = video.current;
    if (!v) return;
    const onSeeked = () => setFrameKey((k) => k + 1);
    v.addEventListener("seeked", onSeeked);
    v.addEventListener("loadeddata", onSeeked);
    return () => {
      v.removeEventListener("seeked", onSeeked);
      v.removeEventListener("loadeddata", onSeeked);
    };
  }, [state]);

  // Seek in output time; the paused stage video follows (HostMedia MainSlot seeks it to the stage time).
  const seek = useCallback((to: number) => {
    playingRef.current = false;
    video.current?.pause();
    setPlaying(false);
    const out = Math.max(0, Math.min(total, to));
    outRef.current = out;
    setT(out);
  }, [total]);
  const seekSource = useCallback((s: number) => seek(outputForSource(segs, s)), [seek, segs]);

  const toggle = useCallback(() => {
    if (playing) {
      playingRef.current = false;
      video.current?.pause();
      setPlaying(false);
    } else {
      if (outRef.current >= total - 1e-3) {
        outRef.current = 0;
        setT(0);
      }
      setPlaying(true);
    }
  }, [playing, total]);

  // Test hook for scripts/scrub-check.mjs and closeup-check.mjs (host only).
  useEffect(() => {
    if (!loaded) return;
    const a = loaded.analysis;
    (window as unknown as { __scope?: object }).__scope = {
      seek: seekSource,
      seekOut: seek,
      play: () => setPlaying(true),
      pause: () => {
        playingRef.current = false;
        video.current?.pause();
        setPlaying(false);
      },
      state: () => {
        const st = stateAt(a, segs, outRef.current);
        return { out: outRef.current, mode: st.mode, source: st.sourceTime, closeUp: st.closeUp?.index ?? null,
          total, videoTime: video.current?.currentTime ?? null };
      },
      segments: () => segs,
      settled: () => {
        const v = video.current;
        const want = stageTime(a, stateAt(a, segs, outRef.current));
        const imgs = [...document.images].every((i) => i.complete && i.naturalWidth > 0);
        return !!v && v.readyState >= 2 && !v.seeking && Math.abs(v.currentTime - want) < 0.02 && imgs;
      },
    };
  }, [seek, seekSource, loaded, segs, total]);

  if (!clipParam) return <ClipPicker />;
  if (typeof state === "string") return <p style={{ fontFamily: T.sans, padding: 24 }}>{state}</p>;
  const { analysis: a, tracks } = state;
  const btn = { background: "#22303A", color: T.text, border: "none", borderRadius: 6, padding: "8px 14px",
    cursor: "pointer", fontSize: 15 } as const;
  const frame = 1 / a.source.fps;
  const st = stateAt(a, segs, t);

  if (exportLayout) {
    return (
      <HostMediaProvider src={state.video} base={state.base} video={video} frameKey={frameKey}
        sourceW={a.source.width} sourceH={a.source.height}>
        <div data-export={exportLayout} style={{ position: "absolute", left: 0, top: 0 }}>
          <ExportFrame layout={exportLayout} analysis={a} tracks={tracks} outputTime={t} media={MEDIA} />
        </div>
      </HostMediaProvider>
    );
  }

  return (
    <main style={{ background: T.bg, minHeight: "100vh", padding: 16, fontFamily: T.sans, color: T.text }}>
      <HostMediaProvider src={state.video} base={state.base} video={video} frameKey={frameKey} sourceW={a.source.width}
        sourceH={a.source.height}>
        <Player analysis={a} tracks={tracks} outputTime={t} media={MEDIA} width={width} overlays={overlays} />
      </HostMediaProvider>
      <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 12, flexWrap: "wrap", width }}>
        <button style={btn} onClick={toggle}>{playing ? "Pause" : "Play"}</button>
        <button style={btn} onClick={() => seek(t - frame)}>◀ frame</button>
        <button style={btn} onClick={() => seek(t + frame)}>frame ▶</button>
        <input type="range" min={0} max={total} step={frame} value={t} style={{ flex: 1, minWidth: 300 }}
          onChange={(e) => seek(Number(e.target.value))} aria-label="scrub" />
        <span style={{ fontFamily: T.mono }} title="output time / total (source time, mode)">
          {`${fmtTime(t)} / ${fmtTime(total)} (src ${fmtTime(st.sourceTime)}, ${st.mode})`}</span>
      </div>
      <div style={{ display: "flex", gap: 10, alignItems: "center", marginTop: 10, flexWrap: "wrap" }}>
        {a.closeUps.map((c) => (
          <button key={c.index} style={btn} onClick={() => seek(closeUpStart(segs, c.index))}>
            {`Close-up ${c.index}`}</button>
        ))}
        <button style={btn} onClick={() => seek(segs.find((s) => s.mode === "FINAL")?.out0 ?? 0)}>Final</button>
        {segs.some((s) => s.mode === "ABOUT") ? (
          <button style={btn} onClick={() => seek(segs.find((s) => s.mode === "ABOUT")?.out0 ?? 0)}>About</button>
        ) : null}
        {(Object.keys(overlays) as (keyof Overlays)[]).map((k) => (
          <label key={k} style={{ marginLeft: 8 }}>
            <input type="checkbox" checked={overlays[k]} onChange={() => setOverlays({ ...overlays, [k]: !overlays[k] })} />
            {` ${k}`}
          </label>
        ))}
        <a style={{ ...btn, textDecoration: "none" }} href={`${state.base}/analysis.json`} download="analysis.json">
          Download analysis.json</a>
      </div>
      {train && <ReviewBar clipId={state.id} analysis={a} onJump={seekSource} />}
    </main>
  );
}

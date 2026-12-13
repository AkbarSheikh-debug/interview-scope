// Web implementation of the player's video slots. One real <video> (the stage) carries playback and audio; every
// other slot is a canvas that copies its region from that element whenever the frame changes. Stateful code is
// allowed here: this folder is the host, not the player.
import { createContext, type ReactNode, type RefObject, useContext, useEffect, useRef } from "react";
import type { VideoSlotProps } from "../player/media";

interface Ctx {
  src: string | null;
  /** Bundle URL that relative still paths (freeze/NN.png) resolve against. */
  base: string;
  video: RefObject<HTMLVideoElement | null>;
  /** Bumped by the host on every new frame so canvases repaint. */
  frameKey: number;
  sourceW: number;
  sourceH: number;
}

export const HostMediaContext = createContext<Ctx | null>(null);

export function HostMediaProvider(props: Ctx & { children: ReactNode }): ReactNode {
  const { children, ...value } = props;
  return <HostMediaContext.Provider value={value}>{children}</HostMediaContext.Provider>;
}

function useHost(): Ctx {
  const c = useContext(HostMediaContext);
  if (!c) throw new Error("HostMediaProvider missing");
  return c;
}

/** Placement of a source-pixel view inside a slot: scale, then shift. */
function placement(view: VideoSlotProps["view"], width: number, sourceW: number, sourceH: number) {
  const s = width / view[2];
  return { s, w: sourceW * s, h: sourceH * s, x: -view[0] * s, y: -view[1] * s };
}

/** Placement of a still that covers only `box` of the source frame (slow-motion detail layer). */
function boxPlacement(view: VideoSlotProps["view"], width: number, box: NonNullable<VideoSlotProps["stillBox"]>) {
  const s = width / view[2];
  return { s, w: box[2] * s, h: box[3] * s, x: (box[0] - view[0]) * s, y: (box[1] - view[1]) * s };
}

function StillSlot({ still, view, width, height, sourceW, sourceH, stillBox }: VideoSlotProps & { still: string;
  sourceW: number; sourceH: number }): ReactNode {
  const p = stillBox ? boxPlacement(view, width, stillBox) : placement(view, width, sourceW, sourceH);
  return (
    <div style={{ position: "absolute", inset: 0, overflow: "hidden", width, height }}>
      <img src={still} alt="" style={{ position: "absolute", left: p.x, top: p.y, width: p.w, height: p.h }} />
    </div>
  );
}

function MainSlot({ t, view, width, height }: VideoSlotProps): ReactNode {
  const { src, video, sourceW, sourceH } = useHost();
  const p = placement(view, width, sourceW, sourceH);
  // When paused (scrubbing, jumps), follow the requested time; while playing, the video is the clock.
  useEffect(() => {
    const v = video.current;
    if (v && v.paused && Math.abs(v.currentTime - t) > 0.02) v.currentTime = t;
  }, [t, video]);
  if (!src) return <div style={{ width, height, background: "#0b0f12" }} />;
  return (
    <div style={{ position: "absolute", inset: 0, overflow: "hidden", width, height }}>
      <video ref={video} src={src} preload="auto" playsInline
        style={{ position: "absolute", left: p.x, top: p.y, width: p.w, height: p.h }} />
    </div>
  );
}

function CanvasSlot({ view, width, height }: VideoSlotProps): ReactNode {
  const { video, frameKey } = useHost();
  const canvas = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const v = video.current;
    const c = canvas.current?.getContext("2d");
    if (!v || !c) return;
    const paint = () => {
      if (v.readyState >= 2) c.drawImage(v, view[0], view[1], view[2], view[3], 0, 0, width, height);
    };
    paint();
    // a seek may land after this render: repaint when the frame arrives
    v.addEventListener("seeked", paint);
    v.addEventListener("loadeddata", paint);
    return () => {
      v.removeEventListener("seeked", paint);
      v.removeEventListener("loadeddata", paint);
    };
  }, [video, frameKey, view, width, height]);
  return <canvas ref={canvas} width={width} height={height} style={{ display: "block", width, height }} />;
}

export function HostVideo(props: VideoSlotProps): ReactNode {
  const host = useHost();
  if (props.still) {
    const url = /^(\/|https?:|data:|blob:)/.test(props.still) ? props.still : `${host.base}/${props.still}`;
    return <StillSlot {...props} still={url} sourceW={host.sourceW} sourceH={host.sourceH} />;
  }
  return props.main ? <MainSlot {...props} /> : <CanvasSlot {...props} />;
}

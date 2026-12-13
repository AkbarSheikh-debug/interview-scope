// Remotion implementation of the player's video slots (web/src/player/media.ts). Every slot is an
// <OffthreadVideo> frozen on the source frame for its time (frame-exact), or an <Img> for freeze
// stills. Source frame k (counted from the first video frame, as the analysis counts) is requested at the middle
// of its slot, videoStartS + (k + 0.5) / fps: the decoder returns the frame at or before the requested time, and
// the working copy's first frame is stamped after 0 (21 ms on the VOA clip), so asking for k / fps returned frame
// k - 1 (caught by the export's A/V sync check).
import type { ReactNode } from "react";
import { Freeze, Img, OffthreadVideo, staticFile, useVideoConfig } from "remotion";
import type { MediaSlots, VideoSlotProps } from "../../web/src/player/media";

export function remotionMedia(clip: string, videoFile: string, fps: number, sourceW: number, sourceH: number,
  videoStartS: number): MediaSlots {
  const place = (view: VideoSlotProps["view"], width: number) => {
    const s = width / view[2];
    return { position: "absolute", left: -view[0] * s, top: -view[1] * s, width: sourceW * s, height: sourceH * s } as const;
  };
  // A still covering only `box` of the source frame (the slow-motion detail layer).
  const placeBox = (view: VideoSlotProps["view"], width: number, box: NonNullable<VideoSlotProps["stillBox"]>) => {
    const s = width / view[2];
    return { position: "absolute", left: (box[0] - view[0]) * s, top: (box[1] - view[1]) * s, width: box[2] * s,
      height: box[3] * s } as const;
  };
  function Video({ t, view, width, height, still, stillBox }: VideoSlotProps): ReactNode {
    const { fps: compFps } = useVideoConfig();
    const box = { position: "absolute", inset: 0, overflow: "hidden", width, height } as const;
    if (still) {
      const style = stillBox ? placeBox(view, width, stillBox) : place(view, width);
      return <div style={box}><Img src={staticFile(`${clip}/${still}`)} style={style} /></div>;
    }
    return (
      <div style={box}>
        <Freeze frame={(videoStartS + (Math.max(0, Math.round(t * fps)) + 0.5) / fps) * compFps}>
          <OffthreadVideo src={staticFile(`${clip}/${videoFile}`)} muted style={place(view, width)} />
        </Freeze>
      </div>
    );
  }
  return { Video };
}

// Remotion root: `Wide` (1920×1080) and `Vertical` (1080×1920). Props carry only the clip id and frame rate
//: analysis.json and tracks.f32 load from public/<clip>/ (`uv run scope render` links the
// bundle there). The duration comes from the same edit list the web player uses.
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { Composition, type CalculateMetadataFunction, continueRender, delayRender, staticFile, useCurrentFrame }
  from "remotion";
import { parseTracks, type Tracks } from "../../web/src/lib/tracks";
import { buildEditList, totalDuration } from "../../web/src/player/editlist";
import { ExportFrame, type ExportLayout, exportSize } from "../../web/src/player/Export";
import type { Analysis } from "../../web/src/types/analysis";
import { remotionMedia } from "./media";

export interface Props extends Record<string, unknown> {
  clip: string;
  /** Output frame rate; 0 = the source frame rate. */
  fps: number;
  /** Timestamp of the video file's first frame (seconds; probed by `scope render`). */
  videoStartS?: number;
  analysis?: Analysis;
}

function Frame({ layout, clip, fps, analysis, videoStartS = 0 }: Props & { layout: ExportLayout }): ReactNode {
  const frame = useCurrentFrame();
  const [tracks, setTracks] = useState<Tracks | null>(null);
  const [handle] = useState(() => delayRender(`tracks.f32 for ${clip}`));
  const a = analysis!;
  useEffect(() => {
    fetch(staticFile(`${clip}/tracks.f32`))
      .then((r) => r.arrayBuffer())
      .then((buf) => {
        setTracks(parseTracks(buf, a.tracksMeta));
        continueRender(handle);
      })
      .catch((e: unknown) => {
        throw e;
      });
  }, [clip, a, handle]);
  const rate = fps || a.source.fps;
  const media = useMemo(() => remotionMedia(clip, a.source.file, a.source.fps, a.source.width, a.source.height,
    videoStartS), [clip, a, videoStartS]);
  if (!tracks) return null;
  return <ExportFrame layout={layout} analysis={a} tracks={tracks} outputTime={frame / rate} media={media} />;
}

const metadata: CalculateMetadataFunction<Props> = async ({ props }) => {
  const analysis = (await (await fetch(staticFile(`${props.clip}/analysis.json`))).json()) as Analysis;
  const fps = props.fps || analysis.source.fps;
  return {
    fps,
    durationInFrames: Math.max(1, Math.ceil(totalDuration(buildEditList(analysis)) * fps - 1e-6)),
    props: { ...props, analysis },
  };
};

const WideFrame = (p: Props): ReactNode => <Frame {...p} layout="wide" />;
const VerticalFrame = (p: Props): ReactNode => <Frame {...p} layout="vertical" />;

export function Root(): ReactNode {
  const defaults: Props = { clip: "reel", fps: 0 };
  return (
    <>
      <Composition id="Wide" component={WideFrame} calculateMetadata={metadata}
        defaultProps={defaults} fps={30} durationInFrames={1} {...exportSize("wide")} />
      <Composition id="Vertical"  component={VerticalFrame}
        calculateMetadata={metadata} defaultProps={defaults} fps={30} durationInFrames={1} {...exportSize("vertical")} />
    </>
  );
}

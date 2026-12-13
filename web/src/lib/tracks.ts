// Reader for tracks.f32: little-endian Float32, shaped [numChannels, numFrames], NaN = not visible.
import type { ChannelName } from "../types/channels";

export interface TracksMetaLike {
  numChannels: number;
  numFrames: number;
  channelNames: string[];
}

export interface Tracks {
  readonly numChannels: number;
  readonly numFrames: number;
  readonly names: readonly string[];
  has(name: ChannelName): boolean;
  /** The whole channel (a view, not a copy). */
  channel(name: ChannelName): Float32Array;
  /** One value; frame is clamped to the valid range. NaN when not visible. */
  value(name: ChannelName, frame: number): number;
}

const HOST_IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

export function parseTracks(buffer: ArrayBuffer, meta: TracksMetaLike): Tracks {
  const { numChannels, numFrames, channelNames } = meta;
  if (channelNames.length !== numChannels) {
    throw new Error(`channelNames has ${channelNames.length} entries, numChannels is ${numChannels}`);
  }
  const expected = numChannels * numFrames * 4;
  if (buffer.byteLength !== expected) {
    throw new Error(`tracks.f32 is ${buffer.byteLength} bytes, expected ${expected}`);
  }
  let data: Float32Array;
  if (HOST_IS_LITTLE_ENDIAN) {
    data = new Float32Array(buffer);
  } else {
    const view = new DataView(buffer);
    data = new Float32Array(numChannels * numFrames);
    for (let i = 0; i < data.length; i++) data[i] = view.getFloat32(i * 4, true);
  }
  const index = new Map(channelNames.map((n, i) => [n, i]));
  const rowOf = (name: string): number => {
    const i = index.get(name);
    if (i === undefined) throw new Error(`channel ${name} is not in this tracks file`);
    return i;
  };
  return {
    numChannels,
    numFrames,
    names: channelNames,
    has: (name) => index.has(name),
    channel: (name) => {
      const r = rowOf(name);
      return data.subarray(r * numFrames, (r + 1) * numFrames);
    },
    value: (name, frame) => {
      const f = Math.min(numFrames - 1, Math.max(0, Math.round(frame)));
      return data[rowOf(name) * numFrames + f] ?? Number.NaN;
    },
  };
}

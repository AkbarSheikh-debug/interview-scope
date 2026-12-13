"""Frame IO for the working copy: decode with exact frame indices, write debug MP4s."""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np


def frames(path: Path, fmt: str = "rgb24", max_width: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, image) in display order. The working copy is CFR, so index = time * fps."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.codec_context.thread_type = "AUTO"
        for i, f in enumerate(c.decode(s)):
            if max_width and f.width > max_width:
                h = int(round(f.height * max_width / f.width / 2)) * 2
                f = f.reformat(width=max_width, height=h)
            yield i, f.to_ndarray(format=fmt)


class DebugVideo:
    """H.264 debug MP4 writer (BGR frames), downscaled to `width`."""

    def __init__(self, path: Path, fps: float, src_w: int, src_h: int, width: int, crf: int):
        self.scale = min(1.0, width / src_w)
        self.w = int(round(src_w * self.scale / 2)) * 2
        self.h = int(round(src_h * self.scale / 2)) * 2
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = av.open(str(path), "w")
        rate = Fraction(fps).limit_denominator(1001)
        self.s = self.c.add_stream("libx264", rate=rate)
        cc = self.s.codec_context
        cc.width, cc.height, cc.pix_fmt = self.w, self.h, "yuv420p"
        cc.options = {"crf": str(crf), "preset": "veryfast"}
        self.i = 0
        self.rate = rate

    def resize(self, bgr: np.ndarray) -> np.ndarray:
        if self.scale == 1.0:
            return bgr
        return cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)

    def write(self, bgr: np.ndarray) -> None:
        if bgr.shape[1] != self.w or bgr.shape[0] != self.h:
            bgr = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(bgr), format="bgr24")
        vf.pts = self.i
        vf.time_base = 1 / self.rate
        self.i += 1
        for p in self.s.encode(vf):
            self.c.mux(p)

    def close(self) -> None:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()


def read_frames(path: str, indices: list[int], fps: float) -> dict[int, np.ndarray]:
    """RGB frames by working-copy index, decoded from the original file (seek, then decode forward)."""
    import av

    out: dict[int, np.ndarray] = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        start = float(s.start_time * s.time_base) if s.start_time is not None else 0.0
        for i in sorted(set(indices)):
            t = start + i / fps
            c.seek(max(0, int((t - 1.0) / tb)), stream=s, backward=True)
            last = None
            for f in c.decode(s):
                if f.time is None:
                    continue
                j = int(round((f.time - start) * fps))
                last = f
                if j >= i:
                    break
            if last is not None:
                out[i] = last.to_ndarray(format="rgb24")
    return out

"""Read and write tracks.f32: little-endian float32, shaped [numChannels, numFrames], NaN = not visible."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scope.channels import CHANNEL_NAMES
from scope.schema import TracksMeta

DTYPE = np.dtype("<f4")


class Tracks:
    """A [channels, frames] float32 matrix with name lookup."""

    def __init__(self, names: list[str], data: np.ndarray):
        if data.ndim != 2 or data.shape[0] != len(names):
            raise ValueError(f"data shape {data.shape} does not match {len(names)} channel names")
        self.names = list(names)
        self.data = np.ascontiguousarray(data, dtype=DTYPE)
        self._index = {n: i for i, n in enumerate(self.names)}

    @classmethod
    def empty(cls, names: list[str], num_frames: int) -> Tracks:
        return cls(names, np.full((len(names), num_frames), np.nan, dtype=DTYPE))

    @property
    def num_frames(self) -> int:
        return int(self.data.shape[1])

    def __getitem__(self, name: str) -> np.ndarray:
        return self.data[self._index[name]]

    def __setitem__(self, name: str, values: np.ndarray) -> None:
        self.data[self._index[name]] = values

    def meta(self) -> TracksMeta:
        return TracksMeta(num_channels=len(self.names), num_frames=self.num_frames, channel_names=self.names)

    def write(self, path: Path) -> None:
        order = [CHANNEL_NAMES.index(n) for n in self.names]
        if order != sorted(order):
            raise ValueError("channels must be in channels.py order")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.data.astype(DTYPE, copy=False).tobytes(order="C"))

    @classmethod
    def read(cls, path: Path, meta: TracksMeta) -> Tracks:
        raw = path.read_bytes()
        expected = meta.num_channels * meta.num_frames * DTYPE.itemsize
        if len(raw) != expected:
            raise ValueError(f"{path} is {len(raw)} bytes, expected {expected}")
        data = np.frombuffer(raw, dtype=DTYPE).reshape(meta.num_channels, meta.num_frames).copy()
        return cls(meta.channel_names, data)

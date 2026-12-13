"""Dilated temporal convolution network for the learned moment picker (Phase 9).

Input [B, F, T] features (scope.picker.features); outputs per time step: a moment logit (would a reviewer put a
close-up here), cue-kind logits and region logits. Non-causal (the whole answer is known), receptive field
1 + 2 * (k - 1) * (2^levels - 1) steps: about 51 s at 10 Hz with 8 levels and k = 3.
"""

from __future__ import annotations

import torch
from torch import nn

CUE_KINDS: tuple[str, ...] = ("brow_raise", "head_tilt", "smile", "open_hands", "pitch_peak", "repetition", "pause",
                              "hedge", "topic_shift")
REGIONS: tuple[str, ...] = ("forehead", "eyes", "mouth", "face", "upper_body")


class Block(nn.Module):
    def __init__(self, ch: int, k: int, dilation: int, dropout: float):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation), nn.GroupNorm(8, ch), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation), nn.GroupNorm(8, ch), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PickerTCN(nn.Module):
    def __init__(self, n_features: int, hidden: int = 192, levels: int = 8, kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv1d(n_features, hidden, 1)
        self.blocks = nn.Sequential(*[Block(hidden, kernel, 2**i, dropout) for i in range(levels)])
        self.moment = nn.Conv1d(hidden, 1, 1)
        self.cue = nn.Conv1d(hidden, len(CUE_KINDS), 1)
        self.region = nn.Conv1d(hidden, len(REGIONS), 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.blocks(self.inp(x))
        return self.moment(h)[:, 0], self.cue(h), self.region(h)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

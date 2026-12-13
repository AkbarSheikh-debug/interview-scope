"""Light-ASD active speaker detection model, vendored for the full profile (s05_asd).

Source: https://github.com/Junhua-Liao/Light-ASD (model/Model.py, model/Encoder.py, model/Classifier.py, loss.py),
"A Light Weight Model for Active Speaker Detection", Liao et al., CVPR 2023. Weights: weight/pretrain_AVA_CVPR.model
(trained on AVA-ActiveSpeaker). Layers, parameter names and the inference recipe are unchanged; only the
training-only code (losses, the visual-only head, the trainer) is left out and the style is adapted.

MIT License

Copyright (c) 2023 Liao Junhua

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

VIDEO_FPS = 25  # the model was trained on 25 fps face crops
MFCC_PER_FRAME = 4  # 100 MFCC frames per second


def _bn2(c: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(c, momentum=0.01, eps=0.001)


def _bn3(c: int) -> nn.BatchNorm3d:
    return nn.BatchNorm3d(c, momentum=0.01, eps=0.001)


class AudioBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.relu = nn.ReLU()
        self.m_3 = nn.Conv2d(cin, cout, kernel_size=(3, 1), padding=(1, 0), bias=False)
        self.bn_m_3 = _bn2(cout)
        self.t_3 = nn.Conv2d(cout, cout, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.bn_t_3 = _bn2(cout)
        self.m_5 = nn.Conv2d(cin, cout, kernel_size=(5, 1), padding=(2, 0), bias=False)
        self.bn_m_5 = _bn2(cout)
        self.t_5 = nn.Conv2d(cout, cout, kernel_size=(1, 5), padding=(0, 2), bias=False)
        self.bn_t_5 = _bn2(cout)
        self.last = nn.Conv2d(cout, cout, kernel_size=(1, 1), padding=(0, 0), bias=False)
        self.bn_last = _bn2(cout)

    def forward(self, x):
        x3 = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_m_3(self.m_3(x))))))
        x5 = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_m_5(self.m_5(x))))))
        return self.relu(self.bn_last(self.last(x3 + x5)))


class VisualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, is_down: bool = False):
        super().__init__()
        self.relu = nn.ReLU()
        st = (1, 2, 2) if is_down else (1, 1, 1)
        self.s_3 = nn.Conv3d(cin, cout, kernel_size=(1, 3, 3), stride=st, padding=(0, 1, 1), bias=False)
        self.bn_s_3 = _bn3(cout)
        self.t_3 = nn.Conv3d(cout, cout, kernel_size=(3, 1, 1), padding=(1, 0, 0), bias=False)
        self.bn_t_3 = _bn3(cout)
        self.s_5 = nn.Conv3d(cin, cout, kernel_size=(1, 5, 5), stride=st, padding=(0, 2, 2), bias=False)
        self.bn_s_5 = _bn3(cout)
        self.t_5 = nn.Conv3d(cout, cout, kernel_size=(5, 1, 1), padding=(2, 0, 0), bias=False)
        self.bn_t_5 = _bn3(cout)
        self.last = nn.Conv3d(cout, cout, kernel_size=(1, 1, 1), padding=(0, 0, 0), bias=False)
        self.bn_last = _bn3(cout)

    def forward(self, x):
        x3 = self.relu(self.bn_t_3(self.t_3(self.relu(self.bn_s_3(self.s_3(x))))))
        x5 = self.relu(self.bn_t_5(self.t_5(self.relu(self.bn_s_5(self.s_5(x))))))
        return self.relu(self.bn_last(self.last(x3 + x5)))


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = VisualBlock(1, 32, is_down=True)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.block2 = VisualBlock(32, 64)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.block3 = VisualBlock(64, 128)
        self.maxpool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        x = self.block3(self.pool2(self.block2(self.pool1(self.block1(x)))))
        x = x.transpose(1, 2)
        b, t, c, w, h = x.shape
        x = self.maxpool(x.reshape(b * t, c, w, h))
        return x.view(b, t, c)


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = AudioBlock(1, 32)
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
        self.block2 = AudioBlock(32, 64)
        self.pool2 = nn.MaxPool3d(kernel_size=(1, 1, 3), stride=(1, 1, 2), padding=(0, 0, 1))
        self.block3 = AudioBlock(64, 128)

    def forward(self, x):
        x = self.block3(self.pool2(self.block2(self.pool1(self.block1(x)))))
        x = torch.mean(x, dim=2, keepdim=True)
        return x.squeeze(2).transpose(1, 2)


class BGRU(nn.Module):
    def __init__(self, channel: int):
        super().__init__()
        self.gru_forward = nn.GRU(input_size=channel, hidden_size=channel, num_layers=1, bias=True, batch_first=True)
        self.gru_backward = nn.GRU(input_size=channel, hidden_size=channel, num_layers=1, bias=True, batch_first=True)
        self.gelu = nn.GELU()

    def forward(self, x):
        x, _ = self.gru_forward(x)
        x = torch.flip(self.gelu(x), dims=[1])
        x, _ = self.gru_backward(x)
        return self.gelu(torch.flip(x, dims=[1]))


class ASDModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.visualEncoder = VisualEncoder()
        self.audioEncoder = AudioEncoder()
        self.GRU = BGRU(128)

    def forward_visual_frontend(self, x):  # [B, T, 112, 112] uint8-range grey
        b, t, w, h = x.shape
        x = (x.view(b, 1, t, w, h) / 255 - 0.4161) / 0.1688
        return self.visualEncoder(x)

    def forward_audio_frontend(self, x):  # [B, 4T, 13] MFCC
        return self.audioEncoder(x.unsqueeze(1).transpose(2, 3))

    def forward_audio_visual_backend(self, a, v):
        return torch.reshape(self.GRU(a + v), (-1, 128))


class LossAV(nn.Module):
    """Only the scoring head of the original lossAV (FC 128 -> 2; the score is the class-1 logit)."""

    def __init__(self):
        super().__init__()
        self.FC = nn.Linear(128, 2)

    def forward(self, x):
        return self.FC(x.squeeze(1))[:, 1]


class LightASD(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ASDModel()
        self.lossAV = LossAV()

    @torch.no_grad()
    def score(self, mfcc: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
        """Per-frame speaking score (logit; > 0 = speaking) for one window: mfcc [1, 4T, 13], faces [1, T, 112, 112]."""
        a = self.model.forward_audio_frontend(mfcc)
        v = self.model.forward_visual_frontend(faces)
        return self.lossAV(self.model.forward_audio_visual_backend(a, v))


def load(path: Path, device: str) -> LightASD:
    net = LightASD()
    state = torch.load(path, map_location="cpu", weights_only=True)
    own = net.state_dict()
    missing = [k for k in own if k not in state and k.replace("module.", "") not in state]
    if missing:
        raise RuntimeError(f"Light-ASD weights do not match the vendored model: missing {missing[:5]}")
    net.load_state_dict({k: state[k] for k in own}, strict=True)
    return net.to(device).eval()

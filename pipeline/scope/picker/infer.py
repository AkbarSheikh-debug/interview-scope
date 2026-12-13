"""Run the learned moment picker inside s11 (ONNX Runtime, CPU: the model is small).

`load` returns (picker, None) or (None, reason). The picker is used only when its file exists, its feature list
matches this code, and its held-out evaluation beat the rules (picker.json `beatsHeuristic`); otherwise s11 keeps
the heuristic ranking and records why.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scope.picker.features import FEATURES, cache_features


class Picker:
    def __init__(self, onnx_path: Path, meta: dict):
        import onnxruntime as ort

        self.meta = meta
        self.rate_hz = float(meta["rateHz"])
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def moment_prob(self, cache: Path) -> tuple[np.ndarray, np.ndarray]:
        """(probability a reviewer puts a close-up here, t seconds) on the picker's grid."""
        X, t = cache_features(cache, self.rate_hz)
        logit = self.session.run(["moment"], {"features": X.T[None].astype(np.float32)})[0][0]
        return 1.0 / (1.0 + np.exp(-logit)), t


def load(model_dir: Path, require_validated: bool = True) -> tuple[Picker | None, str | None]:
    onnx_path, meta_path = model_dir / "picker.onnx", model_dir / "picker.json"
    if not onnx_path.exists() or not meta_path.exists():
        return None, f"no model in {model_dir} (run scope train after reviewing 30+ clips)"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("features") != list(FEATURES):
        return None, "model was trained on a different feature list; retrain"
    if require_validated and not meta.get("beatsHeuristic"):
        return None, "model did not beat the rules on held-out clips"
    return Picker(onnx_path, meta), None

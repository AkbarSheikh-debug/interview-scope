"""Phase 9: learned moment picker scaffold. Features from real analysed caches, targets, the network, the
30-clip bar, the fallback to the rules, and a training smoke run with ONNX parity.

The smoke run uses labels written to a temporary file for this test only (the analysis's own close-ups as
"approved", other candidates as "rejected"). They are not human reviews: the model is trained with allow_few and is
never marked as beating the rules, so s11 would not use it.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from scope import REPO_ROOT
from scope.config import load_config
from scope.picker.features import FEATURES, cache_features
from scope.picker.train import Label, pair_accuracy, targets

VOA = REPO_ROOT / "cache" / "28965772b6af2cb6"
SPEECH = REPO_ROOT / "cache" / "a39d0439177e855d"
NEEDED = ("analysis.json", "candidates.json", "face_channels.npz", "motion.npz", "body.npz", "audio.json")
HAVE = all((c / n).exists() for c in (VOA, SPEECH) for n in NEEDED)
need_caches = pytest.mark.skipif(not HAVE, reason="analyse the VOA and speech clips first")


@need_caches
def test_features_from_the_real_interview():
    X, t = cache_features(VOA, 10.0)
    assert X.shape == (t.size, len(FEATURES)) and t.size > 2000
    assert np.isfinite(X).all() and np.abs(X).max() <= 10
    guest = X[:, FEATURES.index("guest_speaking")]
    other = X[:, FEATURES.index("other_speaking")]
    assert 0.4 < guest.mean() < 0.7 and 0.05 < other.mean() < 0.3  # the guest answers, the interviewer asks
    assert np.mean((guest > 0) & (other > 0)) < 0.05
    voiced = X[:, FEATURES.index("voiced")]
    assert voiced[guest > 0].mean() > voiced[(guest == 0) & (other == 0)].mean()


def test_targets_from_reviews():
    t = np.arange(0, 20, 0.1)
    y, w, cue, reg = targets(t, [Label(5.0, True, "brow_raise", "forehead"), Label(12.0, False, None, None)],
                             0.5, 0.1, 3.0)
    assert y[50] == pytest.approx(1.0) and y[120] < 1e-6
    assert w[120] == 3.0 and w[0] == pytest.approx(0.1) and w[50] == 1.0
    assert cue[50] == 0 and reg[50] == 0 and cue[120] == -1


def test_pair_accuracy():
    assert pair_accuracy(np.array([0.9, 0.1, 0.5]), [(0, 1), (2, 1)]) == 1.0
    assert pair_accuracy(np.array([0.1, 0.9]), [(0, 1)]) == 0.0


def test_network_size_and_shapes():
    torch = pytest.importorskip("torch")
    from scope.picker.model import CUE_KINDS, REGIONS, PickerTCN, n_params

    pc = load_config().picker
    net = PickerTCN(len(FEATURES), pc.hidden, pc.levels, pc.kernel, pc.dropout).eval()
    assert 1_000_000 < n_params(net) < 5_000_000  # "a few million parameters"
    with torch.no_grad():
        m, c, r = net(torch.zeros(1, len(FEATURES), 777))
    assert m.shape == (1, 777) and c.shape == (1, len(CUE_KINDS), 777) and r.shape == (1, len(REGIONS), 777)


def test_training_refuses_below_the_review_bar(tmp_path):
    cfg = load_config()
    cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"annotations": tmp_path / "none.jsonl"})})
    from scope.picker.train import train

    with pytest.raises(RuntimeError, match="needs at least 30"):
        train(cfg, out_dir=tmp_path / "m")


def test_s11_falls_back_to_the_rules_without_a_model(tmp_path):
    from scope.picker import infer

    picker, why = infer.load(tmp_path)
    assert picker is None and "no model" in why


def _smoke_labels(path, cache):
    a = json.loads((cache / "analysis.json").read_text(encoding="utf-8"))
    used = {i for c in a["closeUps"] for i in c["evidenceIds"]}
    lines = []
    for c in a["closeUps"]:
        lines.append({"version": 1, "clipId": cache.name, "closeUpIndex": c["index"], "evidenceIds": c["evidenceIds"],
                      "freezeS": c["freezeS"], "decision": "approve", "nudgeFrames": 0, "region": None, "cue": None,
                      "createdAt": "2026-12-14T00:00:00Z"})
    for e in [e for e in a["evidence"] if e["id"] not in used][:3]:
        lines.append({"version": 1, "clipId": cache.name, "closeUpIndex": 1, "evidenceIds": [e["id"]],
                      "freezeS": e["atS"], "decision": "reject", "nudgeFrames": 0, "region": None, "cue": None,
                      "createdAt": "2026-12-14T00:00:00Z"})
    with open(path, "a", encoding="utf-8") as f:
        for d in lines:
            f.write(json.dumps(d) + "\n")


@need_caches
def test_training_smoke_run_exports_matching_onnx(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from scope.picker import infer
    from scope.picker.train import train

    ann = tmp_path / "test_only_labels.jsonl"
    for c in (VOA, SPEECH):
        _smoke_labels(ann, c)
    cfg = load_config()
    cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"annotations": ann}),
                                 "picker": cfg.picker.model_copy(update={"epochs": 25, "hidden": 64, "levels": 6})})
    rep = train(cfg, allow_few=True, out_dir=tmp_path / "m", log=lambda s: None)
    assert len(rep["trainClips"]) == 1 and len(rep["heldOutClips"]) == 1
    assert rep["losses"][-1] < rep["losses"][0]
    assert rep["beatsHeuristic"] is False  # allow_few never qualifies

    picker, why = infer.load(tmp_path / "m")
    assert picker is None and "did not beat" in why  # s11 keeps the rules
    picker, _ = infer.load(tmp_path / "m", require_validated=False)
    prob, t = picker.moment_prob(VOA)
    assert prob.shape == t.shape and np.all((prob >= 0) & (prob <= 1))

    assert rep["onnxMaxDiff"] < 1e-4  # the exported model matches torch on real features (checked in train)


@need_caches
def test_s11_learned_mode_reranks_only_and_falls_back(tmp_path):
    """On the real VOA cache: with no usable model s11 keeps the rules and says why; with a model it re-ranks the
    same measured candidates (same kinds, times and metrics, new rank scores)."""
    pytest.importorskip("onnx")
    from scope.job import Job
    from scope.picker.train import train
    from scope.stages.s11_candidates import Cand, rerank_learned

    def cands() -> list[Cand]:
        ev = json.loads((VOA / "candidates.json").read_text(encoding="utf-8"))["evidence"]
        return [Cand(e["cueKind"], e["atS"], e["startS"], e["endS"], e["score"], dict(e["metrics"])) for e in ev]

    base = load_config()
    learned = base.model_copy(update={
        "candidates": base.candidates.model_copy(update={"detector": "learned"}),
        "picker": base.picker.model_copy(update={"model_dir": tmp_path / "m", "epochs": 5, "hidden": 32, "levels": 4}),
        "paths": base.paths.model_copy(update={"annotations": tmp_path / "labels.jsonl"})})
    notes: list[str] = []
    job = Job(clip=REPO_ROOT / "fixtures" / "real" / "voa_rudiger_part2.webm", cfg=learned, clip_id=VOA.name,
              log=notes.append)
    cs = cands()
    before = [c.score for c in cs]
    assert rerank_learned(job, cs) == ("heuristic", rerank_learned(job, cands())[1])
    assert [c.score for c in cs] == before and "no model" in notes[0]

    for c in (VOA, SPEECH):
        _smoke_labels(tmp_path / "labels.jsonl", c)
    train(learned, allow_few=True, out_dir=tmp_path / "m", log=lambda s: None)
    meta = json.loads((tmp_path / "m" / "picker.json").read_text(encoding="utf-8"))
    assert meta["beatsHeuristic"] is False
    assert rerank_learned(job, cands())[0] == "heuristic"  # unvalidated: still the rules
    meta["beatsHeuristic"] = True  # pretend it won, to exercise the learned path
    (tmp_path / "m" / "picker.json").write_text(json.dumps(meta), encoding="utf-8")
    cs = cands()
    assert rerank_learned(job, cs) == ("learned", None)
    orig = cands()
    assert [(c.kind, c.at_s, c.metrics) for c in cs] == [(c.kind, c.at_s, c.metrics) for c in orig]
    assert [c.score for c in cs] != [c.score for c in orig] and all(0 <= c.score <= 1 for c in cs)

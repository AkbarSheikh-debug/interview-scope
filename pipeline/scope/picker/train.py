"""Train the learned moment picker on human reviews (Phase 9).

Data: data/annotations/human_verified.jsonl, written by the player's review mode. Each clip with reviews and an
analysed cache folder is one training sequence. Labels come only from people: an approved close-up's freeze time
(with its nudge) is a positive, a rejected one a hard negative, and the rest of the clip a weak negative
(`picker.background_weight`: the reviewer only saw the automatic picks). The cue and region heads learn from
approved moments (the reviewer's tag, else the evidence's kind; the reviewer's region, else the close-up's).

Held-out clips (`picker.heldout_frac`, split by clip) decide whether the model is used. For every pair of an
approved and a rejected s11 candidate in a held-out clip, does the ranker put the approved one higher? The model is
marked `beatsHeuristic` only if its pairwise accuracy is above the rules' score over at least
`picker.min_eval_pairs` pairs.

Refuses to train on fewer than `picker.min_clips` reviewed clips (the plan's 30) unless allow_few is set, which
is for tests only and never marks the model as beating the rules.

Output: <picker.model_dir>/picker.onnx and picker.json (features, rate, heads, split, evaluation).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scope import annotations
from scope.config import Config
from scope.picker.features import FEATURES, cache_features
from scope.picker.model import CUE_KINDS, REGIONS, PickerTCN, n_params


@dataclass
class Label:
    time_s: float
    approved: bool
    cue: str | None
    region: str | None


@dataclass
class ClipData:
    clip_id: str
    cache: Path
    labels: list[Label]


def reviewed_clips(cfg: Config) -> list[ClipData]:
    """Clips with at least one review and an analysed cache folder (analysis.json, candidates.json present)."""
    path = cfg.resolve(cfg.paths.annotations)
    if not path.exists():
        return []
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and isinstance(d.get("clipId"), str) and d["clipId"] not in ids:
            ids.append(d["clipId"])
    out = []
    for cid in ids:
        cache = cfg.resolve(cfg.paths.cache) / cid
        if not (cache / "analysis.json").exists() or not (cache / "candidates.json").exists():
            continue
        a = json.loads((cache / "analysis.json").read_text(encoding="utf-8"))
        fps = float(a["source"]["fps"])
        kinds = {e["id"]: e["cueKind"] for e in a["evidence"]}
        regions = {c["index"]: c["region"] for c in a["closeUps"]}
        labels = []
        for r in annotations.load(path, cid).values():
            approved = r.decision == "approve"
            cue = r.cue or kinds.get(r.evidence_id)
            idx = next((c["index"] for c in a["closeUps"] if c["evidenceIds"][:1] == [r.evidence_id]), None)
            region = r.region or (regions.get(idx) if idx is not None else None)
            labels.append(Label(r.freeze_s + r.nudge_frames / fps, approved, cue if approved else None,
                                region if approved else None))
        if labels:
            out.append(ClipData(cid, cache, labels))
    return out


def targets(t: np.ndarray, labels: list[Label], sigma_s: float, bg_weight: float, neg_weight: float
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(moment target, moment weight, cue index or -1, region index or -1) per time step."""
    y = np.zeros(t.size, np.float32)
    w = np.full(t.size, bg_weight, np.float32)
    cue = np.full(t.size, -1, np.int64)
    reg = np.full(t.size, -1, np.int64)
    for lab in labels:
        g = np.exp(-0.5 * ((t - lab.time_s) / sigma_s) ** 2).astype(np.float32)
        near = np.abs(t - lab.time_s) <= 2 * sigma_s
        if lab.approved:
            y = np.maximum(y, g)
            w[near] = 1.0
            close = np.abs(t - lab.time_s) <= sigma_s
            if lab.cue in CUE_KINDS:
                cue[close] = CUE_KINDS.index(lab.cue)
            if lab.region in REGIONS:
                reg[close] = REGIONS.index(lab.region)
        else:
            w[near] = np.maximum(w[near], neg_weight)
    return y, w, cue, reg


def candidate_pairs(cache: Path, labels: list[Label]) -> tuple[list[dict], list[tuple[int, int]]]:
    """s11 candidates of a clip and (approved index, rejected index) pairs, matched to reviews by time."""
    ev = json.loads((cache / "candidates.json").read_text(encoding="utf-8"))["evidence"]

    def lab(e: dict) -> bool | None:
        hit = [x.approved for x in labels if e["startS"] - 1.0 <= x.time_s <= e["endS"] + 1.0]
        return None if not hit else (True if all(hit) else False if not any(hit) else None)

    marks = [lab(e) for e in ev]
    pos = [i for i, m in enumerate(marks) if m is True]
    neg = [i for i, m in enumerate(marks) if m is False]
    return ev, [(p, n) for p in pos for n in neg]


def learned_scores(prob: np.ndarray, t: np.ndarray, ev: list[dict], pad_s: float) -> np.ndarray:
    """Learned rank score of each candidate: the peak moment probability over its span (padded)."""
    out = np.zeros(len(ev))
    for i, e in enumerate(ev):
        m = (t >= e["startS"] - pad_s) & (t <= e["endS"] + pad_s)
        out[i] = float(prob[m].max()) if m.any() else 0.0
    return out


def pair_accuracy(scores: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    if not pairs:
        return float("nan")
    return float(np.mean([1.0 if scores[p] > scores[n] else 0.5 if scores[p] == scores[n] else 0.0
                          for p, n in pairs]))


def train(cfg: Config, *, allow_few: bool = False, out_dir: Path | None = None, log=print) -> dict:  # noqa: ANN001
    import torch
    import torch.nn.functional as F

    from scope.vram import gpu_stage

    pc = cfg.picker
    clips = reviewed_clips(cfg)
    if len(clips) < pc.min_clips and not allow_few:
        raise RuntimeError(f"{len(clips)} reviewed clips with a cache; the learned picker needs at least "
                           f"{pc.min_clips} (review close-ups with ?mode=train, then run scope train)")
    if len(clips) < 2:
        raise RuntimeError("need at least 2 reviewed clips (one to train on, one to hold out)")
    rng = np.random.default_rng(pc.seed)
    order = rng.permutation(len(clips))
    n_hold = max(1, round(pc.heldout_frac * len(clips)))
    held = [clips[i] for i in order[:n_hold]]
    train_set = [clips[i] for i in order[n_hold:]]
    data = []
    for c in train_set:
        X, t = cache_features(c.cache, pc.rate_hz)
        data.append((X, *targets(t, c.labels, pc.sigma_s, pc.background_weight, pc.negative_weight)))

    torch.manual_seed(pc.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    budget = cfg.gpu.stage_max_gb.get("picker_train", cfg.gpu.default_max_gb)
    t0 = time.perf_counter()
    losses = []
    with gpu_stage("picker_train", budget):
        net = PickerTCN(len(FEATURES), pc.hidden, pc.levels, pc.kernel, pc.dropout).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=pc.lr, weight_decay=1e-4)
        tens = [tuple(torch.from_numpy(a).to(dev) for a in d) for d in data]
        for ep in range(pc.epochs):
            net.train()
            tot = 0.0
            for i in rng.permutation(len(tens)):
                X, y, w, cue, reg = tens[i]
                m, c_log, r_log = net(X.T[None])
                loss = (F.binary_cross_entropy_with_logits(m[0], y, reduction="none") * w).sum() / w.sum()
                if (cue >= 0).any():
                    loss = loss + 0.5 * F.cross_entropy(c_log[0].T, cue, ignore_index=-1)
                if (reg >= 0).any():
                    loss = loss + 0.5 * F.cross_entropy(r_log[0].T, reg, ignore_index=-1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            losses.append(tot / len(tens))
            if ep % 10 == 0 or ep == pc.epochs - 1:
                log(f"epoch {ep:3d} loss {losses[-1]:.4f}")
        net.eval().cpu()

    # held-out evaluation: learned vs the rules' scores on approved/rejected candidate pairs
    pairs_total, learned_hits, rule_hits = 0, 0.0, 0.0
    for c in held:
        X, t = cache_features(c.cache, pc.rate_hz)
        with torch.no_grad():
            prob = torch.sigmoid(net(torch.from_numpy(X).T[None])[0][0]).numpy()
        ev, pairs = candidate_pairs(c.cache, c.labels)
        if not pairs:
            continue
        pairs_total += len(pairs)
        learned_hits += pair_accuracy(learned_scores(prob, t, ev, pc.span_pad_s), pairs) * len(pairs)
        rule_hits += pair_accuracy(np.array([e["score"] for e in ev]), pairs) * len(pairs)
    learned_acc = learned_hits / pairs_total if pairs_total else None
    rule_acc = rule_hits / pairs_total if pairs_total else None
    beats = bool(not allow_few and pairs_total >= pc.min_eval_pairs and learned_acc is not None
                 and rule_acc is not None and learned_acc > rule_acc)

    out = out_dir or cfg.resolve(pc.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "picker.onnx"
    torch.onnx.export(net, (torch.zeros(1, len(FEATURES), 64),), str(onnx_path), dynamo=False,
                      input_names=["features"], output_names=["moment", "cue", "region"],
                      dynamic_axes={"features": {2: "T"}, "moment": {1: "T"}, "cue": {2: "T"}, "region": {2: "T"}})
    # every export is checked against torch on a real clip's features before it is written out
    import onnxruntime as ort

    X, _ = cache_features((held or train_set)[0].cache, pc.rate_hz)
    with torch.no_grad():
        ref = net(torch.from_numpy(X).T[None])[0][0].numpy()
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
        ["moment"], {"features": X.T[None]})[0][0]
    onnx_diff = float(np.abs(ref - got).max())
    if onnx_diff > 1e-3:
        raise RuntimeError(f"ONNX export differs from torch by {onnx_diff:.2e}")
    meta = {
        "version": 1, "features": list(FEATURES), "rateHz": pc.rate_hz, "cueKinds": list(CUE_KINDS),
        "regions": list(REGIONS), "params": n_params(net), "epochs": pc.epochs, "finalLoss": round(losses[-1], 5),
        "onnxMaxDiff": onnx_diff,
        "trainClips": [c.clip_id for c in train_set], "heldOutClips": [c.clip_id for c in held],
        "eval": {"pairs": pairs_total, "learnedPairAccuracy": learned_acc, "heuristicPairAccuracy": rule_acc},
        "beatsHeuristic": beats, "allowFew": allow_few, "seconds": round(time.perf_counter() - t0, 1),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "picker.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {**meta, "losses": losses, "dir": str(out)}

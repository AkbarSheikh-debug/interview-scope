"""A job = one clip + its question, with a cache folder keyed by the clip's content hash.

Stages read and write cache/<clip-hash>/ and can each run alone. A stage is skipped when its outputs
exist and its fingerprint (its config sections + its upstream stages' fingerprints + its code version)
is unchanged, so editing one threshold reruns exactly the stages that depend on it. Each real run gets a run id
that downstream fingerprints include, so a forced rerun of a stage reruns everything after it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scope.config import Config


def file_hash(path: Path, length: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


@dataclass
class Job:
    clip: Path
    cfg: Config
    question: str | None = None
    pronoun: str = "they"
    guest: str | None = None  # --guest speaker override
    credit: str | None = None  # --credit: on-screen source credit ("" clears it); kept in job.json
    transparency: bool | None = None  # --transparency: all "how sure" extras on screen; kept in job.json
    debug: bool = True
    clip_id: str = ""
    log: Callable[[str], None] = print

    def __post_init__(self) -> None:
        self.clip = self.clip.resolve()
        if not self.clip_id:
            self.clip_id = file_hash(self.clip)
        self.cache.mkdir(parents=True, exist_ok=True)
        meta = self.cache / "job.json"
        info = {"clip": str(self.clip), "clipId": self.clip_id}
        old = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
        old.update(info)
        if self.question is not None:
            old["question"] = self.question
        old["pronoun"] = self.pronoun
        if self.guest is not None:
            old["guest"] = self.guest
        if self.credit is not None:
            if self.credit.strip():
                old["credit"] = self.credit.strip()
            else:
                old.pop("credit", None)
        if self.transparency is not None:
            old["transparency"] = bool(self.transparency)
        meta.write_text(json.dumps(old, indent=2), encoding="utf-8")
        self.transparency = bool(old.get("transparency", False))
        self.question = old.get("question")
        self.guest = old.get("guest")
        self.credit = old.get("credit")

    @property
    def cache(self) -> Path:
        return self.cfg.resolve(self.cfg.paths.cache) / self.clip_id

    @property
    def debug_dir(self) -> Path:
        d = self.cfg.resolve(self.cfg.paths.debug) / self.clip_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def reviews_digest(self) -> str:
        """Fingerprint of this clip's review-mode choices (scope.annotations); stages that apply them list it."""
        from scope.annotations import digest

        return digest(self.cfg.resolve(self.cfg.paths.annotations), self.clip_id)

    def path(self, name: str) -> Path:
        return self.cache / name

    def read_json(self, name: str) -> Any:
        return json.loads(self.path(name).read_text(encoding="utf-8"))

    def read_npz(self, name: str) -> dict[str, Any]:
        """All arrays of an .npz, loaded once. (Indexing np.load()'s NpzFile re-reads the array every time.)"""
        import numpy as np

        with np.load(self.path(name), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def write_json(self, name: str, data: Any) -> Path:
        p = self.path(name)
        p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        return p


@dataclass
class Stage:
    name: str
    run: Callable[[Job], dict]
    outputs: list[str]
    config_keys: list[str]  # config sections or dotted keys ("face.max_faces") that affect this stage
    depends: list[str] = field(default_factory=list)
    version: int = 1  # bump when the stage's code changes its outputs
    job_keys: list[str] = field(default_factory=list)  # job fields that affect it (e.g. "guest")
    env_keys: list[str] = field(default_factory=list)  # env vars whose *presence* (never value) affects it
    full_only: bool = False  # skipped in the fast profile; consumers check the profile


def _lookup(cfg: dict, key: str) -> Any:
    """Config value by dotted key: "face.max_faces"."""
    node: Any = cfg
    for part in key.split("."):
        node = node[part]
    return node


def fingerprint(job: Job, stage: Stage, upstream: dict[str, str]) -> str:
    cfg = job.cfg.model_dump(mode="json")
    payload = {
        "stage": stage.name,
        "version": stage.version,
        "config": {k: _lookup(cfg, k) for k in stage.config_keys},
        "job": {k: getattr(job, k) for k in stage.job_keys},
        "env": {k: bool(os.environ.get(k)) for k in stage.env_keys},
        "upstream": {d: upstream[d] for d in stage.depends},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def run_stages(job: Job, stages: list[Stage], only: list[str] | None = None, force: set[str] | None = None) -> dict:
    """Run stages in order. `only` limits which run; upstream fingerprints are still read from disk."""
    force = force or set()
    prints: dict[str, str] = {}
    summary: dict[str, dict] = {}
    for st in stages:
        if st.full_only and job.cfg.profile != "full":
            prints[st.name] = "skipped:fast-profile"
            if only is None or st.name in only:
                job.log(f"[{st.name}] skipped (full profile only)")
            continue
        fp = fingerprint(job, st, prints)
        done = job.path(f"{st.name}.done.json")
        rec = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {}
        recorded = rec.get("fingerprint")
        # Downstream stages chain on fingerprint + run id, so any real rerun (a --force too) invalidates them.
        prints[st.name] = f"{fp}:{rec.get('run', '')}"
        cached = st.name not in force and recorded == fp and all(job.path(o).exists() for o in st.outputs)
        if only is not None and st.name not in only:
            if not cached:
                if not all(job.path(o).exists() for o in st.outputs):
                    raise RuntimeError(f"{st.name} has no outputs yet; run it first")
                job.log(f"[{st.name}] outputs are stale for the current config (not rerun)")
                # Downstream stages chain on what these outputs were really made with, so they rerun
                # once this stage does (a would-be fingerprint here made them look cached later).
                prints[st.name] = f"stale:{recorded}:{rec.get('run', '')}"
            continue
        if cached:
            job.log(f"[{st.name}] cached")
            summary[st.name] = json.loads(done.read_text(encoding="utf-8")).get("summary", {})
            continue
        job.log(f"[{st.name}] running")
        t0 = time.perf_counter()
        result = st.run(job) or {}
        secs = round(time.perf_counter() - t0, 2)
        run_id = uuid.uuid4().hex[:12]
        prints[st.name] = f"{fp}:{run_id}"
        done.write_text(json.dumps({"fingerprint": fp, "run": run_id, "seconds": secs, "profile": job.cfg.profile,
                                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "summary": result}, indent=1),
                        encoding="utf-8")
        job.log(f"[{st.name}] done in {secs}s")
        summary[st.name] = result
    return summary

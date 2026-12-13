"""Review choices from the player's review mode (?mode=train), stored one JSON object per line in
`paths.annotations` (data/annotations/human_verified.jsonl). The web dev server validates each line on write
(web/src/app/annotation.ts); this module reads them back and applies them on the next run:

- reject: the close-up's evidence is not offered for close-ups again (s12/s13/s14 context);
- nudgeFrames: the freeze frame moves by that many frames (s14);
- region: the crop and overlay use that region instead (s14);
- cue: a label for the learned picker (Phase 9); no effect on the run.

The latest line for a (clip, main evidence id) wins. Lines that do not parse are skipped with a warning.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

REGIONS = {"forehead", "eyes", "mouth", "face", "upper_body"}


@dataclass(frozen=True)
class Review:
    evidence_id: str
    evidence_ids: tuple[str, ...]
    freeze_s: float
    decision: str
    nudge_frames: int
    region: str | None
    cue: str | None


def _lines(path: Path, clip_id: str) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and d.get("clipId") == clip_id and d.get("evidenceIds"):
            out.append(d)
    return out


def load(path: Path, clip_id: str) -> dict[str, Review]:
    """Latest review per main evidence id, for one clip."""
    reviews: dict[str, Review] = {}
    for d in _lines(path, clip_id):
        region = d.get("region") if d.get("region") in REGIONS else None
        r = Review(evidence_id=d["evidenceIds"][0], evidence_ids=tuple(d["evidenceIds"]), freeze_s=float(d["freezeS"]),
                   decision=d.get("decision", "approve"), nudge_frames=int(d.get("nudgeFrames", 0)), region=region,
                   cue=d.get("cue"))
        reviews[r.evidence_id] = r
    return reviews


def digest(path: Path, clip_id: str) -> str:
    """Fingerprint of this clip's reviews, so a new review reruns the stages that apply them."""
    return hashlib.sha256(json.dumps(_lines(path, clip_id), sort_keys=True).encode()).hexdigest()[:16]


def rejected_ids(reviews: dict[str, Review], evidence: list[dict]) -> set[str]:
    """Evidence ids rejected in review. An id only counts if that item still covers the reviewed freeze time
    (ids are renumbered when s11's picks change, so a bare id match could hit a different moment)."""
    by = {e["id"]: e for e in evidence}
    out = set()
    for r in reviews.values():
        e = by.get(r.evidence_id)
        if r.decision == "reject" and e and e["startS"] - 1.0 <= r.freeze_s <= e["endS"] + 1.0:
            out.add(r.evidence_id)
    return out

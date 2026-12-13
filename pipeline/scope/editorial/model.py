"""The editorial layer's raw output: words only. Code adds every number, time and geometry afterwards.

- Event cards are anchored by a verbatim quote (code turns it into the card's time).
- Close-ups name their evidence; code derives region, crop, overlay, metric and chart from it.
- The final result's verdict is part of the output only so the validator can prove it is "Inconclusive";
  schema.py makes it a literal anyway.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from scope.schema import EventCategory

CATEGORIES: tuple[str, ...] = EventCategory.__args__  # type: ignore[attr-defined]


class _R(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="forbid")


class RawCard(_R):
    category: EventCategory
    anchor_quote: str
    title: str
    body: str
    evidence_ids: list[str]


class RawCloseUp(_R):
    evidence_ids: list[str] = Field(min_length=1)
    title: str
    quote: str
    observation: str
    possible_meaning: str


class RawFinal(_R):
    lie_verdict: str
    stance_question: str
    stance_answer: str
    stance_summary: str
    pull_quote: str


class RawOutput(_R):
    events: list[RawCard]
    close_ups: list[RawCloseUp]
    final: RawFinal

    def dump(self) -> dict:
        return self.model_dump(by_alias=True)


def _obj(props: dict[str, dict]) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_STR = {"type": "string"}
_IDS = {"type": "array", "items": {"type": "string"}}

# Hand-written so it stays within what constrained decoding accepts (no lengths, formats or $refs).
OUTPUT_SCHEMA: dict = _obj({
    "events": {"type": "array", "items": _obj({
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "anchorQuote": _STR, "title": _STR, "body": _STR, "evidenceIds": _IDS})},
    "closeUps": {"type": "array", "items": _obj({
        "evidenceIds": _IDS, "title": _STR, "quote": _STR, "observation": _STR, "possibleMeaning": _STR})},
    "final": _obj({
        "lieVerdict": {"type": "string", "enum": ["Inconclusive"]},
        "stanceQuestion": _STR, "stanceAnswer": _STR, "stanceSummary": _STR, "pullQuote": _STR}),
})


def parse_raw(text: str) -> tuple[RawOutput | None, list[str]]:
    """Parse a provider's text into RawOutput. Tolerates a ```json fence and <think> blocks around it."""
    import re

    t = re.sub(r"(?s)<think>.*?</think>", "", text).strip()
    fence = re.search(r"(?s)```(?:json)?\s*(.*?)```", t)
    if fence:
        t = fence.group(1).strip()
    if not t.startswith("{"):
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            t = t[a : b + 1]
    try:
        data = json.loads(t)
    except json.JSONDecodeError as e:
        return None, [f"output is not valid JSON: {e}"]
    try:
        return RawOutput.model_validate(data), []
    except Exception as e:  # noqa: BLE001  (pydantic ValidationError, listed for the retry message)
        errs = getattr(e, "errors", None)
        if callable(errs):
            return None, [f"{'.'.join(str(x) for x in er['loc'])}: {er['msg']}" for er in errs()][:20]
        return None, [str(e)]


Verdict = Literal["Inconclusive"]

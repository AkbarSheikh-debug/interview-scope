"""Product rules enforced in code, not config.

These are deliberately not in config.yaml: no setting may relax them.
The banned-word check applies to *generated* text (LLM or template). Fixed UI copy lives in
web/src/player/copy.ts and is outside the LLM's reach.
"""

from __future__ import annotations

import re
from typing import Final

VERDICT: Final = "Inconclusive"

# Whole words, with inflections. "tell" is banned in every form because code cannot tell a noun from a verb.
_BANNED_STEMS: Final[tuple[str, ...]] = (
    r"lie|lies|lied|lying|liar|liars",
    r"deceptive|deceptively|deception|deceive|deceives|deceived|deceiving|deceit|deceitful",
    r"nervous|nervously|nervousness",
    r"guilty|guilt|guiltily",
    r"honest|honestly|honesty|dishonest|dishonestly|dishonesty",
    r"truthful|truthfully|truthfulness|untruthful",
    r"tell|tells|telling|told|telltale",
    r"prove|proves|proved|proven|proving|proof",
    r"reveal|reveals|revealed|revealing",
    r"hide|hides|hid|hidden|hiding",
)
BANNED_RE: Final = re.compile(r"\b(?:" + "|".join(_BANNED_STEMS) + r")\b", re.IGNORECASE)

# Lie-folklore signals that must never be computed or shown.
FORBIDDEN_SIGNALS: Final[tuple[str, ...]] = (
    "gaze_aversion",
    "blink_rate",
    "self_touch",
    "micro_expression",
)


def find_banned(text: str) -> list[str]:
    """Return the banned words found in generated text (lower-cased, in order of appearance)."""
    return [m.group(0).lower() for m in BANNED_RE.finditer(text)]


# Generated text must not describe the forbidden signals either (a card saying "he looks away" would show one).
_FORBIDDEN_TEXT_RE: Final = re.compile(
    r"\b(?:gaze|gazes|gazing|looks? away|looking away|eye contact|blink|blinks|blinking|blinked|"
    r"micro[- ]?expressions?|self[- ]?touch(?:es|ing)?|"
    r"touch(?:es|ing|ed)? (?:his|her|their) (?:face|nose|mouth|neck))\b",
    re.IGNORECASE,
)


def find_forbidden_signals(text: str) -> list[str]:
    """Mentions of gaze aversion, blinking, self-touching or micro-expressions in generated text."""
    return [m.group(0).lower() for m in _FORBIDDEN_TEXT_RE.finditer(text)]

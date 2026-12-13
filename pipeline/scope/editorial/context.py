"""What the editorial layer knows: the question, the guest's words, the evidence. Plus the text checks it needs.

Quotes are matched on normalised words (case and punctuation ignored; quotes must be exact substrings
of the transcript), within one run of consecutive guest words. "…" or "..." joins fragments that must
appear in order, close together ("Maybe… one of twenty…").
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from scope.text import norm

_QUOTED = re.compile(r"“([^”]*)”|\"([^\"]*)\"")
_ELLIPSIS = re.compile(r"\s*(?:…|\.\.\.)\s*")
_NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+(?:[.,]\d+)?")
_NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000, "twice": 2, "thrice": 3,
}
_NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)

PRONOUNS = {
    "he": {"subj": "he", "obj": "him", "poss": "his", "s": True},
    "she": {"subj": "she", "obj": "her", "poss": "her", "s": True},
    "they": {"subj": "they", "obj": "them", "poss": "their", "s": False},
}


@dataclass
class Match:
    start: int  # word index of the first matched word
    end: int  # word index of the last matched word
    start_s: float
    end_s: float


@dataclass
class Context:
    question: str
    pronoun: str
    words: list[dict]
    speakers: list[str]
    guest_id: str
    evidence: list[dict]
    closeup_count: int
    closeup_gap_s: float
    card_range: tuple[int, int]
    runs: list[list[int]] = field(default_factory=list)
    _tok: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._tok = [norm(w["text"]) for w in self.words]
        self.runs = []
        for i, s in enumerate(self.speakers):
            if s != self.guest_id:
                continue
            if self.runs and self.runs[-1][-1] == i - 1:
                self.runs[-1].append(i)
            else:
                self.runs.append([i])

    # ---------------------------------------------------------------- lookups
    @property
    def by_id(self) -> dict[str, dict]:
        return {e["id"]: e for e in self.evidence}

    def pron(self, form: str = "subj", cap: bool = False) -> str:
        p = PRONOUNS.get(self.pronoun, PRONOUNS["they"])[form]
        return p.capitalize() if cap else p

    def verb(self, singular: str, plural: str) -> str:
        """Agreement with the pronoun: he begins / they begin."""
        return singular if PRONOUNS.get(self.pronoun, PRONOUNS["they"])["s"] else plural

    def text_of(self, start: int, end: int) -> str:
        return " ".join(self.words[i]["text"] for i in range(start, end + 1))

    # ---------------------------------------------------------------- quotes
    def _find_fragment(self, toks: list[str], after: int = -1) -> list[tuple[int, int]]:
        out = []
        n = len(toks)
        for run in self.runs:
            rt = [self._tok[i] for i in run]
            for k in range(len(run) - n + 1):
                if run[k] > after and rt[k : k + n] == toks:
                    out.append((run[k], run[k + n - 1]))
        return out

    def find_quote(self, quote: str, near_s: float | None = None, max_span_s: float = 15.0) -> Match | None:
        """Locate a quote in the guest's words (closest to near_s if several). None if not verbatim."""
        frags = [f for f in _ELLIPSIS.split(quote.strip().strip("“”\"'‘’")) if f.strip()]
        frag_toks = [[t for t in (norm(x) for x in f.split()) if t] for f in frags]
        frag_toks = [f for f in frag_toks if f]
        if not frag_toks:
            return None
        best: Match | None = None
        for a, b in self._find_fragment(frag_toks[0]):
            end, ok = b, True
            for toks in frag_toks[1:]:
                nxt = [m for m in self._find_fragment(toks, after=end)
                       if self.words[m[1]]["endS"] - self.words[a]["startS"] <= max_span_s]
                if not nxt:
                    ok = False
                    break
                end = nxt[0][1]
            if not ok:
                continue
            m = Match(a, end, self.words[a]["startS"], self.words[end]["endS"])
            if best is None or (near_s is not None and abs(m.start_s - near_s) < abs(best.start_s - near_s)):
                best = m
        return best


def quoted_spans(text: str) -> list[str]:
    """Text inside “curly” or "straight" double quotes."""
    return [a or b for a, b in _QUOTED.findall(text)]


def unquoted(text: str) -> str:
    return _QUOTED.sub(" ", text)


def numbers_in(text: str) -> list[tuple[str, float, int]]:
    """(token, value, decimals) for digits and number words outside quotes."""
    t = unquoted(text)
    out = []
    for m in _NUMBER.finditer(t):
        tok = m.group(0).replace("−", "-").replace(",", ".")
        dec = len(tok.split(".")[1]) if "." in tok else 0
        out.append((m.group(0), abs(float(tok)), dec))
    for m in _NUMBER_WORD_RE.finditer(t):
        out.append((m.group(0), float(_NUMBER_WORDS[m.group(0).lower()]), 0))
    return out


def metric_values(items: list[dict]) -> list[float]:
    vals = []
    for e in items:
        for v in e.get("metrics", {}).values():
            if isinstance(v, int | float):
                vals.append(abs(float(v)))
            elif isinstance(v, str):
                vals += [abs(float(x.replace(",", "."))) for x in _NUMBER.findall(v)]
    return vals


def number_traces(value: float, decimals: int, allowed: list[float]) -> bool:
    """A number written with `decimals` places traces to a measured value if it is that value, rounded."""
    return any(round(v, decimals) == round(value, decimals) for v in allowed)

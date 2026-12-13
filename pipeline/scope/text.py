"""Word-level text helpers: normalisation, syllable estimate, hedge and filler tagging."""

from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w'’-]+", re.UNICODE)
_VOWELS = re.compile(r"[aeiouy]+")


def norm(word: str) -> str:
    """Lower-case, strip punctuation and ellipses: 'Look,' -> 'look', 'Maybe…' -> 'maybe'."""
    return _PUNCT.sub("", word.lower()).replace("’", "'").strip("-'")


# Common words the vowel-group rule gets wrong. Only speaking rate uses syllables, so a rough count is fine.
_SYLLABLE_EXCEPTIONS = {
    "maybe": 2, "people": 2, "recipe": 3, "anyone": 3, "someone": 2, "everyone": 3, "create": 2,
    "business": 2, "every": 2, "being": 2, "idea": 3, "ideas": 3, "really": 2, "area": 3, "quiet": 2,
    "science": 2, "doing": 2, "going": 2, "seeing": 2, "society": 4, "ai": 2,
}


def syllables(word: str) -> int:
    """English syllable estimate (vowel groups with common corrections). Numbers count 2 per digit group."""
    w = norm(word)
    if not w:
        return 0
    if w in _SYLLABLE_EXCEPTIONS:
        return _SYLLABLE_EXCEPTIONS[w]
    if w.isdigit():
        return 2 * len(re.findall(r"\d{1,3}", w))
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return 1
    n = len(_VOWELS.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1  # silent final e: "make", "since"
    if w.endswith("ed") and not w.endswith(("ted", "ded")) and n > 1:
        n -= 1  # "looked", "raised"
    return max(1, n)


def tag_phrases(tokens: list[str], phrases: list[str]) -> list[bool]:
    """Mark every token that is part of any phrase (phrases matched on normalised tokens)."""
    marks = [False] * len(tokens)
    normed = [norm(t) for t in tokens]
    for phrase in phrases:
        parts = [norm(p) for p in phrase.split()]
        k = len(parts)
        for i in range(len(normed) - k + 1):
            if normed[i : i + k] == parts:
                for j in range(i, i + k):
                    marks[j] = True
    return marks


# Function words, for topic-shift overlap (content words only). Not a style judgement.
STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before being below
between both but by can can't could couldn't did didn't do does doesn't doing don't down during each even few
for from further get gets got had hadn't has hasn't have haven't having he he'd he'll he's her here here's
hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself just know
let's like me more most mustn't my myself no nor not now of off on once one only or other ought our ours
ourselves out over own really right said same say says see she she'd she'll she's should shouldn't so some
such than that that's the their theirs them themselves then there there's these they they'd they'll they're
they've thing things think this those through to too under until up us very want was wasn't we we'd we'll
we're we've well were weren't what what's when when's where where's which while who who's whom why why's will
with won't would wouldn't yeah yes you you'd you'll you're you've your yours yourself yourselves um uh er erm
hmm okay ok
""".split())  # noqa: SIM905


def display_word(word: str) -> str:
    """A transcript word without surrounding punctuation, case kept: 'Look,' -> 'Look'."""
    return re.sub(r"^[^\w']+|[^\w']+$", "", word, flags=re.UNICODE)


def ends_sentence(word: str) -> bool:
    return bool(re.search(r"[.?!]['\"”’)]*$", word.strip()))

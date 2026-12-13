"""Template editorial writer: no LLM. Builds every card, close-up and final field from the evidence.

This is the always-works fallback. It must pass
the same validator as an LLM: every number comes from the cited evidence's metrics, every quote is the
guest's words verbatim, no banned words.
"""

from __future__ import annotations

from scope.editorial.context import Context
from scope.editorial.model import RawCard, RawCloseUp, RawFinal, RawOutput
from scope.rules import VERDICT, find_banned
from scope.text import display_word, ends_sentence, norm

# Close-up preference: the cues the reel zooms into first, then the rest.
CLOSEUP_ORDER = ("brow_raise", "pitch_peak", "repetition", "head_tilt", "smile", "open_hands", "pause", "hedge",
                 "topic_shift")
PAIRS = {"brow_raise": ("pitch_peak",), "pitch_peak": ("brow_raise",), "smile": ("open_hands",),
         "open_hands": ("smile",)}
CATEGORY = {"brow_raise": "FACIAL_MOVEMENT", "head_tilt": "FACIAL_MOVEMENT", "smile": "FACIAL_MOVEMENT",
            "pitch_peak": "WORD_CHOICE", "repetition": "REPETITION", "hedge": "QUALIFICATION", "pause": "PAUSE",
            "topic_shift": "TOPIC"}
FIRST_PERSON = {"i", "i'm", "i've", "i'll", "i'd", "we", "we're", "we've", "we'll", "my", "our", "me", "us"}


def _clean(text: str) -> str:
    return " ".join(display_word(t) for t in text.split() if display_word(t))


def quote_near(ctx: Context, t: float, max_words: int) -> str | None:
    """Up to max_words guest words around time t, within one turn and one sentence, with no banned words."""
    for run in ctx.runs:
        if not (ctx.words[run[0]]["startS"] - 0.5 <= t <= ctx.words[run[-1]]["endS"] + 0.5):
            continue
        k = min(range(len(run)), key=lambda j: abs(ctx.words[run[j]]["startS"] - t))
        a = k
        while a > 0 and k - a < max_words // 2 and not ends_sentence(ctx.words[run[a - 1]]["text"]):
            a -= 1
        b = k
        while b + 1 < len(run) and b - a + 1 < max_words and not ends_sentence(ctx.words[run[b]]["text"]):
            b += 1
        for shrink in range(0, b - a + 1):
            for lo in range(a, a + shrink + 1):
                hi = b - (shrink - (lo - a))
                if hi < lo:
                    continue
                text = _clean(ctx.text_of(run[lo], run[hi]))
                if text and not find_banned(text) and ctx.find_quote(text) is not None:
                    return text
        return None
    return None


def pull_quote(ctx: Context, max_words: int) -> tuple[str, float] | None:
    """The guest's closing stance in their own words, from their last answer that has clean words: of its last
    three short sentences (<= max_words), the latest with a first-person word, else its last short sentence,
    else its last max_words words."""
    for run in reversed(ctx.runs):
        sentences, cur = [], []
        for i in run:
            cur.append(i)
            if ends_sentence(ctx.words[i]["text"]):
                sentences.append(cur)
                cur = []
        if cur:
            sentences.append(cur)
        short = [s for s in reversed(sentences) if 3 <= len(s) <= max_words]
        # a first-person sentence wins only among the last few: the stance is at the end of the answer
        first_person = [s for s in short[:3] if FIRST_PERSON & {norm(ctx.words[i]["text"]) for i in s}]
        for sent in [*first_person, *short]:
            text = _clean(ctx.text_of(sent[0], sent[-1]))
            if not find_banned(text):
                return text, ctx.words[sent[0]]["startS"]
        tail = run[-max_words:]
        text = _clean(ctx.text_of(tail[0], tail[-1]))
        if text and not find_banned(text):
            return text, ctx.words[tail[0]]["startS"]
    return None


# ------------------------------------------------------------------------------------------ texts


def _closeup_text(ctx: Context, e: dict) -> tuple[str, str, str]:
    """(title, observation, possible meaning) for a close-up on evidence e."""
    m, k, poss = e["metrics"], e["cueKind"], ctx.pron("poss")
    if k == "brow_raise":
        return ("Raised eyebrows", f"The eyebrows lift {m['browRaiseSd']} SD above {poss} usual position.",
                "Raised eyebrows can add emphasis to the words around them.")
    if k == "pitch_peak":
        return ("A rise in pitch",
                f"Pitch reaches {m['peakF0Hz']} Hz on “{m['word']}”, {m['pctAboveBaseline']}% above {poss} "
                f"{m['baselineHz']} Hz median.",
                "A higher pitch may draw attention to this word.")
    if k == "repetition":
        return ("Repeated words", f"“{m['phrase']}” comes {m['count']} times in {m['withinS']} s.",
                "Repeating a phrase may buy time or add emphasis.")
    if k == "head_tilt":
        return ("Head tilt", f"The line between the eyes tilts {m['tiltDeg']}° {m['direction']}.",
                "A tilted head can accompany thinking or a softer tone.")
    if k == "smile":
        return ("A smile", f"The lip corners rise, with a smile score of {m['smileScore']}.",
                "A smile can soften what is being said.")
    if k == "open_hands":
        return ("Open hands", f"Both palms turn open, with an open-palm score of {m['palmsOpenScore']}.",
                "Open hands may accompany an explanation.")
    if k == "pause":
        return ("A pause", f"Silence of {m['pauseS']} s before “{m['wordAfter']}”.",
                "A pause can give time to choose the next words.")
    if k == "hedge":
        return ("A qualification", f"“{m['phrase']}” qualifies the statement.",
                "A qualifier can signal uncertainty or soften a claim.")
    return ("A new subject", f"The answer turns to “{m['firstWords']}”.",
            "A change of subject may frame what follows.")


def _card_text(ctx: Context, e: dict) -> tuple[str, str]:
    m, k, poss = e["metrics"], e["cueKind"], ctx.pron("poss")
    if k == "brow_raise":
        return "Raised eyebrows", f"The eyebrows lift {m['browRaiseSd']} SD above {poss} usual position."
    if k == "head_tilt":
        return "A head tilt", f"The line between the eyes tilts {m['tiltDeg']}° {m['direction']}."
    if k == "smile":
        return "A smile", f"The lip corners rise; smile score {m['smileScore']}."
    if k == "pitch_peak":
        return ("Stress on one word",
                f"Pitch reaches {m['peakF0Hz']} Hz on “{m['word']}”, {m['pctAboveBaseline']}% above {poss} median.")
    if k == "repetition":
        return "Repeated words", f"“{m['phrase']}” comes {m['count']} times in {m['withinS']} s."
    if k == "hedge":
        if m.get("type") == "qualifier":
            return "A qualifying word", f"“{m['phrase']}” qualifies what comes next."
        return "A hedge", f"“{m['phrase']}” softens the statement."
    if k == "pause":
        return "A pause", f"Silence of {m['pauseS']} s before “{m['wordAfter']}”."
    if m.get("type") == "answer start":
        return "A new answer", f"{ctx.pron('subj', cap=True)} {ctx.verb('begins', 'begin')}: “{m['firstWords']}”."
    return "A new subject", f"The answer turns to “{m['firstWords']}”."


# ------------------------------------------------------------------------------------------ picks


def pick_closeups(ctx: Context, count: int) -> list[dict]:
    """Spread picks: rounds over the cue kinds in reel order, each taking its best item that keeps the gap."""
    by_kind = {k: sorted((e for e in ctx.evidence if e["cueKind"] == k), key=lambda e: -e["score"])
               for k in CLOSEUP_ORDER}
    chosen: list[dict] = []
    while len(chosen) < count:
        added = False
        for k in CLOSEUP_ORDER:
            if len(chosen) >= count:
                break
            for e in by_kind[k]:
                if e in chosen:
                    continue
                spaced = all(abs(e["atS"] - c["atS"]) >= ctx.closeup_gap_s for c in chosen)
                if spaced and quote_near(ctx, e["atS"], 8):
                    chosen.append(e)
                    added = True
                    break
        if not added:
            break
    return sorted(chosen, key=lambda e: e["atS"])


def write(ctx: Context, quote_words: int = 8, pull_words: int = 8) -> RawOutput:
    pron = ctx.pron("subj")
    # ---- close-ups
    closeups = []
    for e in pick_closeups(ctx, ctx.closeup_count):
        ids = [e["id"]]
        for other in ctx.evidence:  # brow + pitch, smile + palms: one close-up, both cited
            if other["cueKind"] in PAIRS.get(e["cueKind"], ()) and abs(other["atS"] - e["atS"]) <= 1.0:
                ids.append(other["id"])
        title, obs, meaning = _closeup_text(ctx, e)
        closeups.append(RawCloseUp(evidence_ids=ids, title=title, quote=quote_near(ctx, e["atS"], quote_words) or "",
                                   observation=obs, possible_meaning=meaning))

    # ---- event cards: opening, evidence spread over time (close-up evidence first), closing
    cmin, cmax = ctx.card_range
    first = ctx.runs[0] if ctx.runs else []
    opening = _clean(ctx.text_of(first[0], first[min(3, len(first) - 1)])) if first else ""
    pq = pull_quote(ctx, pull_words)
    cards: list[tuple[float, RawCard]] = []
    if opening:
        cards.append((ctx.words[first[0]]["startS"], RawCard(
            category="OPENING_WORDS", anchor_quote=opening, title="Opening words",
            body=f"The answer opens with “{opening}”.", evidence_ids=[])))
    picked_ids = {i for c in closeups for i in c.evidence_ids}
    # Close-up evidence first, then a round-robin over the cue kinds (scores are not comparable across kinds).
    rest: dict[str, list[dict]] = {}
    for e in sorted(ctx.evidence, key=lambda e: -e["score"]):
        if e["cueKind"] in CATEGORY and e["id"] not in picked_ids:
            rest.setdefault(e["cueKind"], []).append(e)
    pool = [e for e in ctx.evidence if e["id"] in picked_ids and e["cueKind"] in CATEGORY]
    while any(rest.values()):
        pool += [v.pop(0) for v in rest.values() if v]
    used_times = [t for t, _ in cards] + ([pq[1]] if pq else [])
    for e in pool:
        if len(cards) >= cmax - 1:
            break
        if any(abs(e["atS"] - t) < 2.0 for t in used_times) or (pq and e["atS"] >= pq[1]):
            continue  # the closing position is the last card
        anchor = quote_near(ctx, e["atS"], 5)
        if not anchor:
            continue
        title, body = _card_text(ctx, e)
        cards.append((e["atS"], RawCard(category=CATEGORY[e["cueKind"]], anchor_quote=anchor, title=title,
                                        body=body, evidence_ids=[e["id"]])))
        used_times.append(e["atS"])
    if pq:
        cards.append((pq[1] + 1e-3, RawCard(category="CLOSING_POSITION", anchor_quote=pq[0],
                                            title="The closing position",
                                            body=f"The answer ends on “{pq[0]}”.", evidence_ids=[])))
    cards.sort(key=lambda tc: tc[0])
    _ = cmin  # fewer cards than min are reported by the validator; the template cannot invent evidence

    final = RawFinal(lie_verdict=VERDICT, stance_question=f"What did {pron} actually say?",
                     stance_answer=f"In {ctx.pron('poss')} own words",
                     stance_summary=(f"The closing words, as spoken: “{pq[0]}”." if pq else "The answer is quoted, "
                                     "not judged."),
                     pull_quote=pq[0] if pq else "")
    return RawOutput(events=[c for _, c in cards], close_ups=closeups, final=final)

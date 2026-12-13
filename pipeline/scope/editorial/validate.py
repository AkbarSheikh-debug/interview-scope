"""s13 validator: the code gate on everything the editorial layer writes, in code rather than in the prompt.

Rejects, with a list of errors the retry prompt can quote back:
- a verdict other than "Inconclusive";
- a banned word, or a mention of a forbidden signal (gaze, blinking, self-touch, micro-expressions);
- a quote that is not the guest's words verbatim (anchors, close-up quotes, the pull quote, and anything
  inside double quotes in any text);
- a number that does not trace to the evidence the text cites (numbers inside verbatim quotes are the
  guest's own words and exempt);
- unknown evidence ids, the wrong number of close-ups, close-ups closer than the minimum gap;
- the writing rules that code can check (title length, "may/can" in possible meanings, one-sentence
  observations, short stance answer, pull quote length, card count, opening and closing cards).
"""

from __future__ import annotations

import re

from scope.config import EditorialRulesCfg
from scope.editorial.context import Context, metric_values, number_traces, numbers_in, quoted_spans
from scope.editorial.model import RawOutput
from scope.rules import VERDICT, find_banned, find_forbidden_signals

_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z“\"])")


def expected_closeups(evidence: list[dict], count: int, gap_s: float) -> int:
    """Close-ups required: the configured count, or fewer if the evidence cannot be spread that far."""
    n, last = 0, None
    for t in sorted(e["atS"] for e in evidence):
        if last is None or t - last >= gap_s:
            n, last = n + 1, t
    return min(count, n)


def _words(s: str) -> int:
    return len([w for w in re.split(r"\s+", s.strip()) if w])


def _text_checks(where: str, text: str, ctx: Context, allowed: list[float], errors: list[str],
                 extra_allowed: list[float] | None = None, verbatim: bool = False) -> None:
    """verbatim=True: the field is the guest's own words (checked for matching elsewhere), so only the
    banned-word and forbidden-signal checks apply."""
    for w in find_banned(text):
        errors.append(f"{where}: banned word {w!r}")
    for w in find_forbidden_signals(text):
        errors.append(f"{where}: describes a signal the tool must not show ({w!r})")
    if verbatim:
        return
    for q in quoted_spans(text):
        if q.strip() and ctx.find_quote(q) is None:
            errors.append(f"{where}: quoted text “{q}” is not in the guest's words verbatim")
    ok = allowed + (extra_allowed or [])
    for tok, val, dec in numbers_in(text):
        if not number_traces(val, dec, ok):
            errors.append(f"{where}: number {tok!r} is not in the cited evidence")


def validate(raw: RawOutput, ctx: Context, rules: EditorialRulesCfg) -> list[str]:
    errors: list[str] = []
    ev = ctx.by_id
    lo, hi = rules.title_words

    # ---- verdict
    if raw.final.lie_verdict != VERDICT:
        errors.append(f"final.lieVerdict must be {VERDICT!r}, got {raw.final.lie_verdict!r}")

    def cited(where: str, ids: list[str]) -> list[dict]:
        bad = [i for i in ids if i not in ev]
        if bad:
            errors.append(f"{where}: unknown evidence ids {bad}")
        return [ev[i] for i in ids if i in ev]

    def title_ok(where: str, title: str) -> None:
        if not lo <= _words(title) <= hi:
            errors.append(f"{where}.title: {_words(title)} words, must be {lo}-{hi}")

    # ---- event cards
    cmin, cmax = ctx.card_range
    cmin = min(cmin, len(ctx.evidence) + 2)  # opening + closing + one per evidence item at most
    if not cmin <= len(raw.events) <= cmax:
        errors.append(f"events: {len(raw.events)} cards, must be {cmin}-{cmax}")
    cats = [c.category for c in raw.events]
    if cats.count("OPENING_WORDS") != 1:
        errors.append("events: need exactly one OPENING_WORDS card")
    if cats.count("CLOSING_POSITION") != 1:
        errors.append("events: need exactly one CLOSING_POSITION card")
    for k, c in enumerate(raw.events):
        where = f"events[{k}]"
        items = cited(where, c.evidence_ids)
        near = items[0]["atS"] if items else None
        if ctx.find_quote(c.anchor_quote, near) is None:
            errors.append(f"{where}.anchorQuote: “{c.anchor_quote}” is not in the guest's words verbatim")
        if _words(c.anchor_quote) > rules.anchor_max_words:
            errors.append(f"{where}.anchorQuote: {_words(c.anchor_quote)} words, at most {rules.anchor_max_words}")
        _text_checks(f"{where}.anchorQuote", c.anchor_quote, ctx, [], errors, verbatim=True)
        title_ok(where, c.title)
        if _words(c.body) > rules.body_max_words:
            errors.append(f"{where}.body: {_words(c.body)} words, at most {rules.body_max_words}")
        allowed = metric_values(items)
        _text_checks(f"{where}.title", c.title, ctx, allowed, errors)
        _text_checks(f"{where}.body", c.body, ctx, allowed, errors)

    # ---- close-ups
    need = expected_closeups(ctx.evidence, ctx.closeup_count, ctx.closeup_gap_s)
    if len(raw.close_ups) != need:
        errors.append(f"closeUps: {len(raw.close_ups)} close-ups, must be exactly {need}")
    primaries: list[tuple[str, float]] = []
    meaning = re.compile(r"\b(" + "|".join(map(re.escape, rules.meaning_words)) + r")\b", re.IGNORECASE)
    for k, c in enumerate(raw.close_ups):
        where = f"closeUps[{k}]"
        items = cited(where, c.evidence_ids)
        if not items:
            errors.append(f"{where}: must cite at least one known evidence id")
            continue
        p = items[0]
        primaries.append((p["id"], p["atS"]))
        m = ctx.find_quote(c.quote, p["atS"])
        if m is None:
            errors.append(f"{where}.quote: “{c.quote}” is not in the guest's words verbatim")
        elif abs(m.start_s - p["atS"]) > rules.quote_near_s and abs(m.end_s - p["atS"]) > rules.quote_near_s:
            errors.append(f"{where}.quote: spoken {m.start_s:.1f} s, too far from its evidence ({p['atS']:.1f} s)")
        _text_checks(f"{where}.quote", c.quote, ctx, [], errors, verbatim=True)
        title_ok(where, c.title)
        if not meaning.search(c.possible_meaning):
            errors.append(f"{where}.possibleMeaning: must say 'may' or 'can' (it is one possible meaning)")
        if _SENTENCE_END.search(c.observation.strip()):
            errors.append(f"{where}.observation: one sentence only")
        allowed = metric_values(items)
        for fld in ("title", "observation", "possible_meaning"):
            _text_checks(f"{where}.{fld}", getattr(c, fld), ctx, allowed, errors)
    ids = [i for i, _ in primaries]
    if len(set(ids)) != len(ids):
        errors.append("closeUps: two close-ups share the same main evidence")
    times = sorted(t for _, t in primaries)
    for a, b in zip(times, times[1:], strict=False):
        if b - a < ctx.closeup_gap_s:
            errors.append(f"closeUps: two close-ups {b - a:.1f} s apart, minimum {ctx.closeup_gap_s:.0f} s")
            break

    # ---- final result
    f = raw.final
    q_nums = [v for _, v, _ in numbers_in(ctx.question)]
    _text_checks("final.stanceQuestion", f.stance_question, ctx, [], errors, q_nums)
    _text_checks("final.stanceAnswer", f.stance_answer, ctx, [], errors)
    _text_checks("final.stanceSummary", f.stance_summary, ctx, [], errors)
    if _words(f.stance_answer) > rules.stance_answer_max_words:
        errors.append(f"final.stanceAnswer: at most {rules.stance_answer_max_words} words")
    if _words(f.pull_quote) > rules.pull_quote_max_words:
        errors.append(f"final.pullQuote: {_words(f.pull_quote)} words, at most {rules.pull_quote_max_words}")
    if ctx.find_quote(f.pull_quote) is None:
        errors.append(f"final.pullQuote: “{f.pull_quote}” is not in the guest's words verbatim")
    _text_checks("final.pullQuote", f.pull_quote, ctx, [], errors, verbatim=True)
    return errors

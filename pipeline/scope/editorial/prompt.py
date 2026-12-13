"""The request the editorial model gets: fixed writing rules (system) and this clip's words and evidence (user).

The system prompt depends only on config, so it stays byte-identical across clips (cacheable). Everything
clip-specific goes in the user message as JSON.
"""

from __future__ import annotations

import json

from scope.config import EditorialRulesCfg
from scope.editorial.context import Context
from scope.editorial.validate import expected_closeups
from scope.text import ends_sentence

BANNED_FOR_PROMPT = ("lie", "lying", "liar", "deceptive", "deception", "nervous", "guilty", "honest", "truthful",
                     "tell (any form: tells, telling, told)", "proves", "reveals", "hiding")

_SYSTEM = """\
You write the on-screen text for an annotated replay of one interview answer. The replay shows measured, \
observable cues (pitch, pauses, head tilt, raised eyebrows, repeated words, hedges). Your text describes \
what is seen and heard. It never judges whether the speaker is sincere: the replay's verdict is fixed \
as "Inconclusive" and you cannot change it.

You get JSON with the question asked, the transcript split into turns and sentences (with times in \
seconds), the evidence list (each item has an id, a cue kind, a time and its measured numbers), and \
targets for how many cards and close-ups to write. Return only the JSON object described by the schema.

What to write

events: {card_min}-{card_max} event cards, in time order. Exactly one OPENING_WORDS card on the guest's \
first words and exactly one CLOSING_POSITION card on the guest's last stance statement. The others use \
TOPIC, FACIAL_MOVEMENT, REPETITION, WORD_CHOICE, QUALIFICATION or PAUSE and cite the evidence they \
describe in evidenceIds. anchorQuote is 2-{anchor_words} words the guest says at the moment the card \
should appear.

closeUps: exactly the number in targets.closeUps. Each cites its main evidence id first (a second id \
only for a cue at the same moment, such as raised eyebrows with a pitch peak). No two close-ups may \
share main evidence or have main evidence less than targets.closeUpMinGapS apart. Spread them across \
the answer and prefer different cue kinds. quote is up to {quote_words} words the guest says within \
{quote_near:.0f} s of the evidence; observation is one sentence; possibleMeaning is one sentence.

final: lieVerdict is "Inconclusive". stanceQuestion asks what the guest's position is on the question \
(for example "Does he support a merger?"). stanceAnswer answers it from the words alone in at most \
{stance_words} words; when the guest hedges or does not commit, say so ("No clear endorsement"). \
stanceSummary is one sentence on the guest's stance. pullQuote is at most {pull_words} of the guest's \
words that sum up the stance.

Rules the output is checked against (a failed check sends it back to you)

- Titles: {title_min}-{title_max} words, plain ("Raised eyebrows", "A concern about consumers").
- Card bodies: at most {body_words} words.
- Observation: present tense, what is visible or audible, no adjectives about intent.
- Possible meaning: about communication only, and it must use "may" or "can" (themes: emphasis, buying \
time, softening, signalling uncertainty, drawing attention).
- Quotes (anchorQuote, quote, pullQuote, and anything in double quotes in any text) must be the guest's \
words exactly as in the transcript, in order, from one turn. Use "..." between two fragments of the \
same sentence. Never quote the interviewer.
- Numbers: every number in a card or close-up must be one of the numbers in the evidence it cites, \
written with the same or fewer decimals ("4.3 SD", "216 Hz", "69%"). Do not compute new numbers, \
counts or times. Use no other digits or number words.
- Never write these words, not even inside a quote of the guest (pick other words): {banned}.
- Never describe eye gaze, looking away, eye contact, blinking, touching the face or micro-expressions.
- Pronoun for the guest: the one given in guestPronoun.
"""


def system_prompt(rules: EditorialRulesCfg, card_range: tuple[int, int], quote_words: int) -> str:
    return _SYSTEM.format(
        anchor_words=rules.anchor_max_words, card_min=card_range[0], card_max=card_range[1],
        quote_words=quote_words, quote_near=rules.quote_near_s,
        stance_words=rules.stance_answer_max_words, pull_words=rules.pull_quote_max_words,
        title_min=rules.title_words[0], title_max=rules.title_words[1], body_words=rules.body_max_words,
        banned=", ".join(BANNED_FOR_PROMPT),
    )


def _turns(ctx: Context) -> list[dict]:
    """Consecutive words by one speaker -> a turn, split into sentences with their start times."""
    out: list[dict] = []
    i, n = 0, len(ctx.words)
    while i < n:
        spk = ctx.speakers[i]
        j = i
        while j + 1 < n and ctx.speakers[j + 1] == spk:
            j += 1
        sentences, start = [], i
        for k in range(i, j + 1):
            if ends_sentence(ctx.words[k]["text"]) or k == j:
                sentences.append({"atS": round(ctx.words[start]["startS"], 2), "text": ctx.text_of(start, k)})
                start = k + 1
        who = "guest" if spk == ctx.guest_id else "interviewer" if spk != "OFFSCREEN" else "unknown"
        out.append({"speaker": who, "startS": round(ctx.words[i]["startS"], 2),
                    "endS": round(ctx.words[j]["endS"], 2), "sentences": sentences})
        i = j + 1
    return out


def user_payload(ctx: Context) -> str:
    need = expected_closeups(ctx.evidence, ctx.closeup_count, ctx.closeup_gap_s)
    data = {
        "question": ctx.question,
        "guestPronoun": ctx.pronoun,
        "transcript": _turns(ctx),
        "evidence": [{"id": e["id"], "cueKind": e["cueKind"], "atS": e["atS"], "metrics": e["metrics"]}
                     for e in ctx.evidence],
        "targets": {"cards": list(ctx.card_range), "closeUps": need, "closeUpMinGapS": ctx.closeup_gap_s},
    }
    return json.dumps(data, ensure_ascii=False, indent=1)


def retry_message(errors: list[str]) -> str:
    listed = "\n".join(f"- {e}" for e in errors[:40])
    return (f"The output failed these checks:\n{listed}\n\nReturn the whole corrected JSON object, with every "
            "card, close-up and final field, not only the fixed parts.")

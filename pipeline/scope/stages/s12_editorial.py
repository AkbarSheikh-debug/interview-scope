"""s12 editorial: the words for event cards, close-ups and the final screen.

Flow: build the request from the guest's words and the s11 evidence -> ask the configured provider ->
parse and validate (s13's checks) -> on failure, send the error list back and retry (editorial.max_retries)
-> after the last failure, or if the provider is unreachable, the template writer (no LLM) writes it.
`editorial.provider: template` skips the model entirely.

The model writes words only. Code later adds every time, number, crop and overlay (s14).

Outputs: editorial.json {provider, model, usedTemplate, fallbackReason, attempts, output}
"""

from __future__ import annotations

from scope import annotations
from scope.editorial import template
from scope.editorial.context import Context
from scope.editorial.model import RawOutput, parse_raw
from scope.editorial.prompt import retry_message, system_prompt, user_payload
from scope.editorial.providers import ProviderError, make_provider
from scope.editorial.validate import validate
from scope.job import Job, Stage


def context_from_job(job: Job) -> Context:
    cfg = job.cfg
    words = job.read_json("transcript.json")["words"]
    guest = job.read_json("guest.json")
    evidence = job.read_json("candidates.json")["evidence"]
    reviews = annotations.load(cfg.resolve(cfg.paths.annotations), job.clip_id)
    rejected = annotations.rejected_ids(reviews, evidence)
    evidence = [e for e in evidence if e["id"] not in rejected]  # review mode: never offered again
    return Context(
        question=job.question or "", pronoun=job.pronoun, words=words, speakers=guest["wordSpeakers"],
        guest_id=guest["guestSpeakerId"], evidence=evidence, closeup_count=cfg.closeups.count,
        closeup_gap_s=cfg.closeups.min_gap_s, card_range=card_range(cfg.events, words, guest),
    )


def card_range(ev, words: list[dict], guest: dict) -> tuple[int, int]:
    """(min, max) event cards. The reel's 8-10 assume a long answer; a short one gets a lower minimum, one card per
    `seconds_per_card` of the guest's answer (first to last guest word), so a 17 s clip is not asked for 8."""
    times = [(w["startS"], w["endS"]) for w, s in zip(words, guest["wordSpeakers"], strict=True)
             if s == guest["guestSpeakerId"]]
    span = (times[-1][1] - times[0][0]) if times else 0.0
    low = max(1, min(ev.min_cards, int(span // ev.seconds_per_card)))
    return low, max(low, ev.max_cards)


def write_template(job: Job, ctx: Context) -> RawOutput:
    cc = job.cfg.closeups
    return template.write(ctx, quote_words=cc.quote_max_words, pull_words=job.cfg.editorial.rules.pull_quote_max_words)


def run(job: Job) -> dict:
    ec = job.cfg.editorial
    ctx = context_from_job(job)
    attempts: list[dict] = []
    output: RawOutput | None = None
    reason: str | None = None
    model: str | None = None
    provider = None
    try:
        provider = make_provider(ec, job.path("llm_cache"))
    except ProviderError as e:
        reason = str(e)

    if provider is not None:
        system = system_prompt(ec.rules, ctx.card_range, job.cfg.closeups.quote_max_words)
        messages: list[dict] = [{"role": "user", "content": user_payload(ctx)}]
        for k in range(1 + ec.max_retries):
            try:
                reply = provider.chat(system, messages)
            except ProviderError as e:
                reason = str(e)
                attempts.append({"attempt": k + 1, "error": reason})
                break
            model = reply.model
            raw, errors = parse_raw(reply.text)
            if raw is not None:
                errors = validate(raw, ctx, ec.rules)
            attempts.append({"attempt": k + 1, "cached": reply.cached, "note": reply.note, "errors": errors})
            job.log(f"[s12_editorial] {provider.name} attempt {k + 1}: "
                    + ("passed" if not errors else f"{len(errors)} check(s) failed")
                    + (" (cached)" if reply.cached else ""))
            if not errors:
                output = raw
                break
            messages = [*messages, reply.message, {"role": "user", "content": retry_message(errors)}]
        else:
            reason = f"output failed validation after {1 + ec.max_retries} attempt(s)"
        provider.unload()

    used_template = output is None
    if used_template:
        if provider is not None:
            job.log(f"[s12_editorial] falling back to the template writer: {reason}")
        output = write_template(job, ctx)
    job.write_json("editorial.json", {
        "provider": ec.provider, "model": model, "usedTemplate": used_template, "fallbackReason": reason,
        "attempts": attempts, "output": output.dump(),
    })
    return {"provider": ec.provider, "model": model, "usedTemplate": used_template, "attempts": len(attempts),
            "cards": len(output.events), "closeUps": len(output.close_ups)}


STAGE = Stage(
    name="s12_editorial",
    run=run,
    outputs=["editorial.json"],
    config_keys=["editorial", "events", "closeups.count", "closeups.min_gap_s", "closeups.quote_max_words"],
    depends=["s03_transcript", "s07_guest", "s11_candidates"],
    version=3,  # bump when the template or prompt changes
    job_keys=["question", "pronoun", "reviews_digest"],
    env_keys=["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OLLAMA_HOST"],
)

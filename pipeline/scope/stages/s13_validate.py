"""s13 validate: the code gate between the editorial text and everything that reaches the player.

Re-runs every editorial check (scope/editorial/validate.py) on editorial.json, whoever wrote it, and stops the
pipeline if any fails, so a bad card can never be packed. s12 already retries and falls back to the template,
so a failure here means the template itself broke a rule: a bug to fix, not something to ship.

Outputs: validation.json {ok, errors, provider, usedTemplate}
"""

from __future__ import annotations

from scope.editorial.model import RawOutput
from scope.editorial.validate import validate
from scope.job import Job, Stage
from scope.stages.s12_editorial import context_from_job


class ValidationFailed(RuntimeError):
    pass


def run(job: Job) -> dict:
    ed = job.read_json("editorial.json")
    raw = RawOutput.model_validate(ed["output"])
    ctx = context_from_job(job)
    errors = validate(raw, ctx, job.cfg.editorial.rules)
    ok = not errors
    job.write_json("validation.json", {"ok": ok, "errors": errors, "provider": ed["provider"],
                                       "usedTemplate": ed["usedTemplate"]})
    if not ok:
        listed = "\n  ".join(errors[:20])
        raise ValidationFailed(f"editorial output failed {len(errors)} check(s):\n  {listed}")
    return {"ok": True, "provider": ed["provider"], "usedTemplate": ed["usedTemplate"]}


STAGE = Stage(
    name="s13_validate",
    run=run,
    outputs=["validation.json"],
    config_keys=["editorial.rules", "events", "closeups.count", "closeups.min_gap_s"],
    depends=["s12_editorial"],
    job_keys=["question", "pronoun", "reviews_digest"],
)

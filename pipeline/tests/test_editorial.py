"""Phase 3: the editorial validator, the template writer, the providers and the s12 retry/fallback loop.

The "Done when" for Phase 3: the validator blocks a made-up number, a non-verbatim quote, a banned word and any
verdict other than "Inconclusive". Providers are tested against fakes (a local HTTP server, a fake provider).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from scope.config import ProviderCfg, load_config
from scope.editorial import template
from scope.editorial.context import Context
from scope.editorial.model import OUTPUT_SCHEMA, RawOutput, parse_raw
from scope.editorial.prompt import system_prompt, user_payload
from scope.editorial.providers import (
    CachedProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    Reply,
)
from scope.editorial.validate import validate
from scope.rules import find_banned

ANSWER = ("Look, I mean, you could merge them. You could, you could, you could have government oversight of "
          "the technology. But whether that works is another question. I think it is somewhat crazy to rule it "
          "out. Maybe one of twenty companies will do it. One approach you should consider.")
QUESTION_WORDS = "Should AI companies merge?"


def _words() -> tuple[list[dict], list[str]]:
    words, speakers, t = [], [], 0.0
    for w in QUESTION_WORDS.split():
        words.append({"text": w, "startS": round(t, 2), "endS": round(t + 0.3, 2)})
        speakers.append("SPEAKER_00")
        t += 0.4
    t += 1.0
    for w in ANSWER.split():
        words.append({"text": w, "startS": round(t, 2), "endS": round(t + 0.3, 2)})
        speakers.append("SPEAKER_01")
        t += 0.45
    return words, speakers


def _ev(i: int, kind: str, at: float, metrics: dict, score: float = 1.0) -> dict:
    region = {"brow_raise": "forehead", "head_tilt": "eyes", "smile": "mouth", "open_hands": "upper_body"}
    return {"id": f"ev_{i:02d}", "cueKind": kind, "region": region.get(kind, "face"), "atS": at, "startS": at - 0.2,
            "endS": at + 0.3, "score": score, "metrics": metrics}


EVIDENCE = [
    _ev(1, "brow_raise", 2.7, {"browRaiseSd": 4.3, "holdS": 0.5}),
    _ev(2, "pitch_peak", 2.8, {"peakF0Hz": 221, "word": "Look", "baselineHz": 119, "pctAboveBaseline": 86}),
    _ev(3, "repetition", 7.0, {"phrase": "you could", "count": 3, "withinS": 2.1}),
    _ev(4, "hedge", 11.4, {"phrase": "whether", "type": "qualifier"}),
    _ev(5, "head_tilt", 16.0, {"tiltDeg": 24.7, "direction": "clockwise", "medianTiltDeg": 1.0, "changeDeg": 23.7}),
    _ev(6, "pause", 21.0, {"pauseS": 0.9, "wordBefore": "out.", "wordAfter": "Maybe"}),
    _ev(7, "smile", 24.0, {"smileScore": 0.72}),
    _ev(8, "open_hands", 24.3, {"palmsOpenScore": 1.0}),
]


@pytest.fixture()
def ctx() -> Context:
    words, speakers = _words()
    return Context(question=QUESTION_WORDS, pronoun="he", words=words, speakers=speakers, guest_id="SPEAKER_01",
                   evidence=EVIDENCE, closeup_count=5, closeup_gap_s=4.0, card_range=(3, 10))


@pytest.fixture()
def rules():
    return load_config().editorial.rules


@pytest.fixture()
def good(ctx) -> RawOutput:
    return template.write(ctx)


def _errors(raw: RawOutput, ctx: Context, rules) -> list[str]:
    return validate(RawOutput.model_validate(raw.dump()), ctx, rules)


# ------------------------------------------------------------------------------------------ template + validator


def test_template_passes_the_validator(good, ctx, rules):
    assert validate(good, ctx, rules) == []
    assert good.final.lie_verdict == "Inconclusive"
    assert len(good.close_ups) == 5
    cats = [c.category for c in good.events]
    assert cats[0] == "OPENING_WORDS" and cats[-1] == "CLOSING_POSITION"


def test_validator_blocks_a_made_up_number(good, ctx, rules):
    d = good.dump()
    c = d["closeUps"][0]
    c["observation"] = "Pitch reaches 260 Hz on the word."
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    assert any("'260'" in e for e in errs), errs


def test_validator_allows_numbers_from_cited_evidence_only(good, ctx, rules):
    d = good.dump()
    card = next(c for c in d["events"] if c["evidenceIds"])
    other = next(e for e in EVIDENCE if e["id"] not in card["evidenceIds"] and e["cueKind"] == "head_tilt")
    card["body"] = f"Tilts {other['metrics']['tiltDeg']}° here."
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    assert any("24.7" in e for e in errs), "a number from evidence the card does not cite must fail"


def test_validator_blocks_a_non_verbatim_quote(good, ctx, rules):
    d = good.dump()
    d["closeUps"][1]["quote"] = "You could merge every company"
    d["final"]["pullQuote"] = "One approach you must consider"
    d["events"][1]["body"] = "He says “we will merge”."
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    assert any("closeUps[1].quote" in e for e in errs)
    assert any("final.pullQuote" in e for e in errs)
    assert any("events[1].body" in e and "verbatim" in e for e in errs)


def test_validator_blocks_banned_words(good, ctx, rules):
    for text in ("This reveals the truth.", "He was lying here.", "A clear tell.", "He seems nervous."):
        d = good.dump()
        d["closeUps"][0]["possibleMeaning"] = text.replace(".", " may matter.")
        errs = validate(RawOutput.model_validate(d), ctx, rules)
        assert any("banned word" in e for e in errs), text


def test_validator_blocks_forbidden_signals(good, ctx, rules):
    d = good.dump()
    d["closeUps"][0]["observation"] = "He looks away and avoids eye contact."
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    assert any("signal the tool must not show" in e for e in errs)


@pytest.mark.parametrize("verdict", ["Deceptive", "Truthful", "inconclusive", "Likely lying", ""])
def test_validator_blocks_any_verdict_but_inconclusive(good, ctx, rules, verdict):
    d = good.dump()
    d["final"]["lieVerdict"] = verdict
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    assert any("lieVerdict" in e for e in errs)


def test_validator_checks_closeup_count_and_spacing(good, ctx, rules):
    d = good.dump()
    d["closeUps"] = d["closeUps"][:4]
    assert any("must be exactly 5" in e for e in validate(RawOutput.model_validate(d), ctx, rules))
    d = good.dump()
    d["closeUps"][1]["evidenceIds"] = list(d["closeUps"][0]["evidenceIds"])
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    assert any("share the same main evidence" in e or "apart" in e for e in errs)


def test_validator_checks_writing_rules(good, ctx, rules):
    d = good.dump()
    d["closeUps"][0]["possibleMeaning"] = "This is emphasis."
    d["closeUps"][0]["observation"] = "The brows rise. The voice rises."
    d["events"][1]["title"] = "One"
    d["events"][1]["anchorQuote"] = "you could have government oversight of the technology But whether"
    errs = validate(RawOutput.model_validate(d), ctx, rules)
    joined = "\n".join(errs)
    assert "possibleMeaning" in joined and "one sentence" in joined and "events[1].title" in joined
    assert "events[1].anchorQuote" in joined


def test_quotes_match_across_punctuation_and_ellipsis(ctx):
    assert ctx.find_quote("Look, I mean…") is not None
    assert ctx.find_quote("Maybe… one of twenty") is not None
    assert ctx.find_quote("Should AI companies merge?") is None, "the interviewer's words are not quotable"


def test_template_numbers_come_from_metrics(good):
    """Every digit in template text is in the cited evidence (the validator checks too; this pins the source)."""
    by = {e["id"]: e for e in EVIDENCE}
    for c in good.close_ups:
        vals = {str(v) for i in c.evidence_ids for v in by[i]["metrics"].values()}
        for tok in __import__("re").findall(r"\d+(?:\.\d+)?", c.observation):
            assert tok in vals, (tok, c.observation)


def test_prompt_is_stable_and_complete(ctx, rules):
    s1 = system_prompt(rules, (8, 10), 8)
    assert s1 == system_prompt(rules, (8, 10), 8)
    assert "Inconclusive" in s1 and "may" in s1
    payload = json.loads(user_payload(ctx))
    assert payload["targets"]["closeUps"] == 5
    assert {e["id"] for e in payload["evidence"]} == {e["id"] for e in EVIDENCE}
    speakers = {t["speaker"] for t in payload["transcript"]}
    assert speakers == {"guest", "interviewer"}


def test_parse_raw_tolerates_think_blocks_and_fences(good):
    text = "<think>hmm</think>\n```json\n" + json.dumps(good.dump()) + "\n```"
    raw, errs = parse_raw(text)
    assert raw is not None and errs == []
    raw, errs = parse_raw("{not json")
    assert raw is None and errs


def test_output_schema_is_strict():
    def walk(node):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node["properties"])
            for v in node["properties"].values():
                walk(v)
        if node.get("type") == "array":
            walk(node["items"])

    walk(OUTPUT_SCHEMA)
    assert OUTPUT_SCHEMA["properties"]["final"]["properties"]["lieVerdict"]["enum"] == ["Inconclusive"]


# ------------------------------------------------------------------------------------------ providers (fakes)


class _Fake(BaseHTTPRequestHandler):
    replies: list[dict] = []
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        out = json.dumps(type(self).replies.pop(0)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def server():
    _Fake.replies, _Fake.seen = [], []
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_ollama_provider_sends_schema_and_context(server, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    _Fake.replies = [{"model": "m", "message": {"content": '{"a": 1}'}, "done_reason": "stop"}]
    p = OllamaProvider(ProviderCfg(model="m", url=server, temperature=0.2, num_ctx=16384, think=False), 30)
    r = p.chat("sys", [{"role": "user", "content": "hi"}])
    assert r.text == '{"a": 1}'
    req = _Fake.seen[0]
    assert req["path"] == "/api/chat"
    assert req["body"]["format"] == OUTPUT_SCHEMA and req["body"]["options"]["num_ctx"] == 16384
    assert req["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert req["body"]["think"] is False


def test_ollama_length_cutoff_is_an_error(server, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    _Fake.replies = [{"model": "m", "message": {"content": "{"}, "done_reason": "length"}]
    p = OllamaProvider(ProviderCfg(model="m", url=server), 30)
    with pytest.raises(ProviderError, match="num_ctx"):
        p.chat("s", [{"role": "user", "content": "x"}])


def test_openai_compatible_provider(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _Fake.replies = [{"model": "m", "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}]
    p = OpenAICompatibleProvider("openai_compatible", ProviderCfg(model="m", url=server + "/v1"), 30)
    assert p.chat("s", [{"role": "user", "content": "x"}]).text == "{}"
    req = _Fake.seen[0]
    assert req["path"] == "/v1/chat/completions" and req["auth"] == "Bearer test-key"
    assert req["body"]["response_format"]["json_schema"]["schema"] == OUTPUT_SCHEMA


def test_unreachable_server_raises_provider_error():
    p = OllamaProvider(ProviderCfg(model="m", url="http://127.0.0.1:9"), 2)
    with pytest.raises(ProviderError):
        p.chat("s", [{"role": "user", "content": "x"}])


class FakeProvider:
    name, model = "fake", "fake-1"

    def __init__(self, texts: list[str | Exception]):
        self.texts, self.calls = list(texts), []

    def settings(self) -> dict:
        return {"model": self.model}

    def chat(self, system, messages):
        self.calls.append(messages)
        t = self.texts.pop(0)
        if isinstance(t, Exception):
            raise t
        return Reply(t, {"role": "assistant", "content": t}, self.model)

    def unload(self):
        pass


def test_cached_provider_reuses_replies(tmp_path):
    fake = FakeProvider(["{}"])
    cp = CachedProvider(fake, tmp_path)
    a = cp.chat("s", [{"role": "user", "content": "x"}])
    b = cp.chat("s", [{"role": "user", "content": "x"}])
    assert a.text == b.text and b.cached and len(fake.calls) == 1


# ------------------------------------------------------------------------------------------ s12 loop


def _stage_job(tmp_path, ctx: Context, provider: str = "ollama"):
    from scope.job import Job

    cfg = load_config()
    cfg = cfg.model_copy(update={
        "paths": cfg.paths.model_copy(update={"cache": tmp_path / "cache", "debug": tmp_path / "debug"}),
        "editorial": cfg.editorial.model_copy(update={"provider": provider, "cache": False}),
        "events": cfg.events.model_copy(update={"min_cards": 3}),
    })
    clip = tmp_path / "clip.bin"
    clip.write_bytes(b"x")
    job = Job(clip=clip, cfg=cfg, question=QUESTION_WORDS, pronoun="he", debug=False, log=lambda _m: None)
    job.write_json("transcript.json", {"words": ctx.words})
    job.write_json("guest.json", {"wordSpeakers": ctx.speakers, "guestSpeakerId": ctx.guest_id})
    job.write_json("candidates.json", {"evidence": EVIDENCE})
    return job


def _run_s12(monkeypatch, job, fake):
    from scope.stages import s12_editorial

    monkeypatch.setattr(s12_editorial, "make_provider", lambda cfg, d: fake)
    s12_editorial.run(job)
    return job.read_json("editorial.json")


def test_s12_retries_with_the_error_list_then_accepts(tmp_path, monkeypatch, ctx, good):
    job = _stage_job(tmp_path, ctx)
    bad = good.dump()
    bad["final"]["lieVerdict"] = "Deceptive"
    fake = FakeProvider([json.dumps(bad), json.dumps(good.dump())])
    ed = _run_s12(monkeypatch, job, fake)
    assert not ed["usedTemplate"] and len(ed["attempts"]) == 2
    retry = fake.calls[1][-1]["content"]
    assert "lieVerdict" in retry, "the retry message quotes the validator's errors"


def test_s12_falls_back_to_template_after_failures(tmp_path, monkeypatch, ctx, good):
    job = _stage_job(tmp_path, ctx)
    bad = good.dump()
    bad["closeUps"][0]["observation"] = "He is lying, 999 Hz."
    fake = FakeProvider([json.dumps(bad), json.dumps(bad)])
    ed = _run_s12(monkeypatch, job, fake)
    assert ed["usedTemplate"] and "validation" in ed["fallbackReason"]
    out = RawOutput.model_validate(ed["output"])
    assert validate(out, ctx, job.cfg.editorial.rules) == []
    assert not find_banned(json.dumps(ed["output"]))


def test_s12_falls_back_when_provider_is_down(tmp_path, monkeypatch, ctx):
    job = _stage_job(tmp_path, ctx)
    ed = _run_s12(monkeypatch, job, FakeProvider([ProviderError("cannot reach")]))
    assert ed["usedTemplate"] and "cannot reach" in ed["fallbackReason"]


def test_s13_gate_stops_bad_output(tmp_path, ctx, good):
    from scope.stages import s13_validate

    job = _stage_job(tmp_path, ctx)
    bad = good.dump()
    bad["final"]["lieVerdict"] = "Truthful"
    job.write_json("editorial.json", {"provider": "x", "usedTemplate": False, "output": bad})
    with pytest.raises(s13_validate.ValidationFailed):
        s13_validate.run(job)
    assert job.read_json("validation.json")["ok"] is False


# ------------------------------------------------------------------------------------------ s14 geometry


def test_crop_box_keeps_aspect_and_clamps_zoom():
    from scope.stages.s14_closeups import crop_box

    W, H = 1920, 1080
    box, zoom = crop_box(np.array([[900, 500], [940, 520]]), W, H, 0.4, 3.0, 6.5)
    assert zoom == 6.5 and abs(box[2] / box[3] - W / H) < 1e-2
    box, zoom = crop_box(np.array([[100, 100], [1500, 900]]), W, H, 0.4, 3.0, 6.5)
    assert zoom == 3.0
    box, _ = crop_box(np.array([[0, 0], [10, 10]]), W, H, 0.4, 3.0, 6.5)
    assert box[0] >= 0 and box[1] >= 0, "crop stays inside the frame"


def test_lens_geometry_sign_matches_revision_10():
    from scope.stages.s14_closeups import lens_geometry

    _, deg = lens_geometry(np.array([0.0, 0.0]), np.array([100.0, 10.0]))  # right eye lower: clockwise
    assert deg == pytest.approx(np.degrees(np.arctan2(10, 100)))
    assert deg > 0


def test_freeze_frame_is_the_untouched_source_frame(tmp_path):
    """The still is decoded from the original file at the same frame index as the working copy."""
    from scope.fixtures import write_geometry_clip
    from scope.stages.s14_closeups import read_frames
    from scope.video import frames

    clip = tmp_path / "g.mp4"
    write_geometry_clip(clip)
    want = {i: f for i, f in frames(clip) if i in (0, 17, 64)}
    got = read_frames(str(clip), [64, 0, 17], 30.0)
    for i in want:
        assert np.array_equal(got[i], want[i]), f"frame {i} differs"


# ------------------------------------------------------------------------------------------ review mode


def test_reviews_load_latest_and_reject_only_matching_moments(tmp_path):
    from scope import annotations

    p = tmp_path / "human_verified.jsonl"
    base = {"version": 1, "clipId": "abcdef0123456789", "closeUpIndex": 1, "freezeS": 2.7, "nudgeFrames": 0,
            "region": None, "cue": None, "createdAt": "2026-12-13T00:00:00Z"}
    lines = [
        {**base, "evidenceIds": ["ev_01", "ev_02"], "decision": "reject"},
        {**base, "evidenceIds": ["ev_05"], "freezeS": 16.0, "decision": "approve", "nudgeFrames": 5, "region": "face"},
        {**base, "evidenceIds": ["ev_03"], "freezeS": 99.0, "decision": "reject"},  # id now names another moment
        {**base, "clipId": "ffffffffffffffff", "evidenceIds": ["ev_04"], "decision": "reject"},  # other clip
    ]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n", encoding="utf-8")
    rv = annotations.load(p, "abcdef0123456789")
    assert set(rv) == {"ev_01", "ev_05", "ev_03"}
    assert rv["ev_05"].nudge_frames == 5 and rv["ev_05"].region == "face"
    assert annotations.rejected_ids(rv, EVIDENCE) == {"ev_01"}
    d1 = annotations.digest(p, "abcdef0123456789")
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({**base, "evidenceIds": ["ev_01"], "decision": "approve"}) + "\n")
    assert annotations.digest(p, "abcdef0123456789") != d1, "a new review changes the fingerprint"
    assert annotations.rejected_ids(annotations.load(p, "abcdef0123456789"), EVIDENCE) == set(), "latest wins"


def test_rejected_evidence_is_not_offered_again(tmp_path, ctx):
    from scope.stages.s12_editorial import context_from_job

    job = _stage_job(tmp_path, ctx)
    p = job.cfg.resolve(job.cfg.paths.annotations)
    job.cfg = job.cfg.model_copy(update={"paths": job.cfg.paths.model_copy(
        update={"annotations": tmp_path / "hv.jsonl"})})
    (tmp_path / "hv.jsonl").write_text(json.dumps({
        "version": 1, "clipId": job.clip_id, "closeUpIndex": 1, "evidenceIds": ["ev_05"], "freezeS": 16.0,
        "decision": "reject", "nudgeFrames": 0, "region": None, "cue": None, "createdAt": "2026-12-13T00:00:00Z",
    }) + "\n", encoding="utf-8")
    assert p != tmp_path / "hv.jsonl"
    c = context_from_job(job)
    assert "ev_05" not in c.by_id and "ev_04" in c.by_id
    out = template.write(c)
    assert all("ev_05" not in cu.evidence_ids for cu in out.close_ups)


def test_card_range_scales_with_answer_length():
    from scope.stages.s12_editorial import card_range

    ev = load_config().events

    def rng(span_s: float) -> tuple[int, int]:
        words = [{"startS": 0.0, "endS": 0.5}, {"startS": span_s - 0.5, "endS": span_s}]
        return card_range(ev, words, {"wordSpeakers": ["G", "G"], "guestSpeakerId": "G"})

    assert rng(46.96) == (8, 10)  # the reel's answer keeps its 8-10 cards
    assert rng(17.0) == (3, 10)
    assert rng(2.0) == (1, 10)

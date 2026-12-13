"""Editorial model providers: Anthropic (official SDK), Ollama (native API), vLLM / any OpenAI-compatible server.

Each provider takes a system prompt and a conversation and returns a Reply: the text, plus the assistant
message to append when the validator sends the output back for a retry. Replies are cached on disk by a
SHA-256 of the request, so rerunning later stages costs nothing.

Errors are raised as ProviderError with a message the stage records before falling back to the template.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from scope.config import AnthropicCfg, EditorialCfg, ProviderCfg
from scope.editorial.model import OUTPUT_SCHEMA

USER_AGENT = "InterviewScope/0.1"


class ProviderError(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    message: dict  # {"role": "assistant", "content": ...}, appended before a retry
    model: str
    cached: bool = False
    note: str | None = None  # e.g. "served by fallback model X"


class Provider(Protocol):
    name: str
    model: str

    def settings(self) -> dict: ...

    def chat(self, system: str, messages: list[dict]) -> Reply: ...


# ------------------------------------------------------------------------------------------ cache


class CachedProvider:
    """Wraps a provider with an on-disk response cache keyed by the full request."""

    def __init__(self, inner: Provider, folder: Path, enabled: bool = True):
        self.inner, self.folder, self.enabled = inner, folder, enabled
        self.name, self.model = inner.name, inner.model

    def key(self, system: str, messages: list[dict]) -> str:
        req = {"provider": self.inner.name, "settings": self.inner.settings(), "system": system,
               "messages": messages, "schema": OUTPUT_SCHEMA}
        return hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def unload(self) -> None:
        getattr(self.inner, "unload", lambda: None)()

    def chat(self, system: str, messages: list[dict]) -> Reply:
        path = self.folder / f"{self.key(system, messages)}.json"
        if self.enabled and path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            return Reply(d["text"], d["message"], d["model"], cached=True, note=d.get("note"))
        r = self.inner.chat(system, messages)
        if self.enabled:
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"text": r.text, "message": r.message, "model": r.model, "note": r.note},
                                       ensure_ascii=False), encoding="utf-8")
        return r


# ------------------------------------------------------------------------------------------ Anthropic


class AnthropicProvider:
    """Claude through the official SDK, with structured output and the server-side refusal fallback."""

    name = "anthropic"

    def __init__(self, cfg: AnthropicCfg, timeout_s: float):
        self.cfg, self.timeout_s, self.model = cfg, timeout_s, cfg.model

    def settings(self) -> dict:
        return {"model": self.cfg.model, "effort": self.cfg.effort, "maxTokens": self.cfg.max_tokens,
                "fallbacks": self.cfg.fallbacks}

    def chat(self, system: str, messages: list[dict]) -> Reply:
        import anthropic

        client = anthropic.Anthropic(timeout=self.timeout_s, max_retries=2)
        extra: dict[str, Any] = {}
        if self.cfg.fallbacks:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": self.cfg.fallbacks}
        try:
            with client.beta.messages.stream(
                model=self.cfg.model, max_tokens=self.cfg.max_tokens, system=system, messages=messages,
                output_config={"effort": self.cfg.effort,
                               "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
                **extra,
            ) as stream:
                msg = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise ProviderError("Anthropic authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY "
                                f"in .env ({e.message})") from e
        except anthropic.RateLimitError as e:
            raise ProviderError(f"Anthropic rate limit: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise ProviderError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"cannot reach the Anthropic API: {e}") from e
        if msg.stop_reason == "refusal":
            raise ProviderError("the model declined the request (stop_reason refusal)")
        if msg.stop_reason == "max_tokens":
            raise ProviderError(f"output cut off at max_tokens={self.cfg.max_tokens}")
        text = "".join(b.text for b in msg.content if b.type == "text")
        content = [_block_param(b) for b in msg.content]
        note = f"served by {msg.model}" if msg.model != self.cfg.model else None
        return Reply(text, {"role": "assistant", "content": content}, msg.model, note=note)


def _block_param(block: Any) -> dict:
    """A response content block as a request param, to send back unchanged on a retry (thinking blocks keep
    their signature). Parsed-output helpers the SDK attaches are not part of the API's block."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    d = block.model_dump(exclude_none=True)
    d.pop("parsed_output", None)
    return d


# ------------------------------------------------------------------------------------------ HTTP


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "User-Agent": USER_AGENT, **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise ProviderError(f"{url} returned HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ProviderError(f"cannot reach {url}: {e}") from e


class OllamaProvider:
    """Ollama's native /api/chat: `format` takes the JSON schema and `num_ctx` sets the context window
    (the OpenAI-compatible endpoint cannot set it, and Ollama's default would cut the transcript off)."""

    name = "ollama"

    def __init__(self, cfg: ProviderCfg, timeout_s: float):
        if not cfg.model:
            raise ProviderError("editorial.ollama.model is not set")
        self.cfg, self.timeout_s, self.model = cfg, timeout_s, cfg.model
        host = os.environ.get("OLLAMA_HOST") or cfg.url or "http://localhost:11434"
        self.url = (host if host.startswith("http") else f"http://{host}").rstrip("/")

    def settings(self) -> dict:
        return {"model": self.cfg.model, "temperature": self.cfg.temperature, "numCtx": self.cfg.num_ctx,
                "think": self.cfg.think}

    def chat(self, system: str, messages: list[dict]) -> Reply:
        opts: dict[str, Any] = {}
        if self.cfg.temperature is not None:
            opts["temperature"] = self.cfg.temperature
        if self.cfg.num_ctx:
            opts["num_ctx"] = self.cfg.num_ctx
        body: dict[str, Any] = {"model": self.cfg.model, "stream": False, "format": OUTPUT_SCHEMA, "options": opts,
                                "messages": [{"role": "system", "content": system}, *messages]}
        if self.cfg.think is not None:
            body["think"] = self.cfg.think
        d = _post(f"{self.url}/api/chat", body, {}, self.timeout_s)
        if d.get("done_reason") == "length":
            raise ProviderError("Ollama output cut off at the context or token limit (raise num_ctx)")
        text = d.get("message", {}).get("content", "")
        return Reply(text, {"role": "assistant", "content": text}, d.get("model", self.cfg.model))

    def unload(self) -> None:
        """Free the model's VRAM now instead of after Ollama's keep-alive (later stages may need the GPU)."""
        with contextlib.suppress(ProviderError):
            _post(f"{self.url}/api/generate", {"model": self.cfg.model, "keep_alive": 0}, {}, 60)


class OpenAICompatibleProvider:
    """POST {base}/chat/completions with response_format json_schema (vLLM, LM Studio, hosted APIs)."""

    def __init__(self, name: str, cfg: ProviderCfg, timeout_s: float):
        self.name, self.cfg, self.timeout_s = name, cfg, timeout_s
        base = cfg.url or (os.environ.get("OPENAI_BASE_URL") if name == "openai_compatible" else None)
        if not base:
            raise ProviderError(f"editorial.{name}.url is not set")
        base = base.rstrip("/")
        self.endpoint = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
        self.key = os.environ.get("OPENAI_API_KEY") if name == "openai_compatible" else None
        self.model = cfg.model or ""

    def settings(self) -> dict:
        return {"model": self.cfg.model, "temperature": self.cfg.temperature, "endpoint": self.endpoint}

    def _model(self) -> str:
        if self.model:
            return self.model
        # vLLM serves one model; ask which.
        req = urllib.request.Request(self.endpoint.rsplit("/chat/completions", 1)[0] + "/models",
                                     headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                self.model = json.loads(r.read())["data"][0]["id"]
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"editorial.{self.name}.model is not set and the server did not list one: {e}") from e
        return self.model

    def chat(self, system: str, messages: list[dict]) -> Reply:
        body: dict[str, Any] = {
            "model": self._model(), "messages": [{"role": "system", "content": system}, *messages],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "editorial", "schema": OUTPUT_SCHEMA, "strict": True}},
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        d = _post(self.endpoint, body, headers, self.timeout_s)
        try:
            choice = d["choices"][0]
        except (KeyError, IndexError) as e:
            raise ProviderError(f"unexpected response from {self.endpoint}: {str(d)[:300]}") from e
        if choice.get("finish_reason") == "length":
            raise ProviderError("output cut off at the token limit")
        text = choice.get("message", {}).get("content") or ""
        return Reply(text, {"role": "assistant", "content": text}, d.get("model", self.model))


def make_provider(cfg: EditorialCfg, cache_dir: Path) -> CachedProvider | None:
    """The configured provider wrapped in the response cache; None for `template`."""
    if cfg.provider == "template":
        return None
    inner: Provider
    if cfg.provider == "anthropic":
        inner = AnthropicProvider(cfg.anthropic, cfg.timeout_s)
    elif cfg.provider == "ollama":
        inner = OllamaProvider(cfg.ollama, cfg.timeout_s)
    else:
        inner = OpenAICompatibleProvider(cfg.provider, getattr(cfg, cfg.provider), cfg.timeout_s)
    return CachedProvider(inner, cache_dir, cfg.cache)

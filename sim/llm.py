"""Thin wrapper over the OpenAI SDK pointed at Anthropic's OpenAI-compatible endpoint.

We deliberately use the Chat Completions API + native tool calling only. The
Anthropic API key is read from the ANTHROPIC_API_KEY environment variable and
the base_url is set to Anthropic so a Claude model id is used end-to-end.

Two speed optimisations live here:

1. **Per-agent models.** The User agent only role-plays a customer, so it
   defaults to a fast model (Haiku). The Assistant — the agent actually under
   evaluation — defaults to the configured high-quality model (Opus). Override
   either via the SIM_USER_MODEL / SIM_ASSISTANT_MODEL env vars.

2. **Response cache.** Every completion is memoised (in-memory + on disk under
   .cache/llm/) keyed by a hash of (model, messages, tools, max_tokens). Identical
   requests return instantly without a network round-trip — this makes the
   deterministic conversation prefix, read-only flows, and re-runs near-instant.
   Disable with SIM_CACHE=0.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai import OpenAI

from .config import load_dotenv

load_dotenv()

# The Assistant (evaluated agent) defaults to Opus; the User simulator to Haiku.
DEFAULT_MODEL = os.environ.get("SIM_ASSISTANT_MODEL", "claude-opus-4-8")
FAST_MODEL = os.environ.get("SIM_USER_MODEL", "claude-haiku-4-5")
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1/"
MAX_TOKENS = 1024
_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "llm"

Message = dict[str, Any]
ToolSchema = dict[str, Any]

# One shared OpenAI client (and HTTP connection pool) per process per key.
_shared_client: OpenAI | None = None
# Process-local memory cache layered above the disk cache.
_mem_cache: dict[str, dict[str, Any]] = {}
# Monotonic counter so calls from the two clients can be merged in order.
_call_seq = 0


def _get_client(api_key: str) -> OpenAI:
    global _shared_client
    if _shared_client is None:
        _shared_client = OpenAI(api_key=api_key, base_url=ANTHROPIC_BASE_URL)
    return _shared_client


def _cache_enabled() -> bool:
    return os.environ.get("SIM_CACHE", "1") != "0"


def _cache_key(model: str, messages: list[Message], tools: list[ToolSchema] | None, max_tokens: int) -> str:
    payload = json.dumps(
        {"model": model, "messages": messages, "tools": tools, "max_tokens": max_tokens},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_load(key: str) -> dict[str, Any] | None:
    if key in _mem_cache:
        return _mem_cache[key]
    path = _CACHE_DIR / f"{key}.json"
    if path.exists():
        data = json.loads(path.read_text())
        _mem_cache[key] = data
        return data
    return None


def _cache_store(key: str, data: dict[str, Any]) -> None:
    _mem_cache[key] = data
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (_CACHE_DIR / f"{key}.json").write_text(json.dumps(data))


def _normalize(message: Any) -> dict[str, Any]:
    """Convert an OpenAI response message into a plain, cacheable dict."""
    tool_calls = None
    if getattr(message, "tool_calls", None):
        tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
            for tc in message.tool_calls
        ]
    return {"content": message.content, "tool_calls": tool_calls}


def _to_message(data: dict[str, Any]) -> SimpleNamespace:
    """Rebuild the lightweight message shape the agents consume (matches the
    scripted fake client used in tests)."""
    tool_calls = None
    if data.get("tool_calls"):
        tool_calls = [
            SimpleNamespace(
                id=tc["id"],
                function=SimpleNamespace(name=tc["name"], arguments=tc["arguments"]),
            )
            for tc in data["tool_calls"]
        ]
    return SimpleNamespace(content=data.get("content"), tool_calls=tool_calls)


class LLMClient:
    """One method: complete(). Adds per-agent model choice + response caching."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None, name: str = "llm") -> None:
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it (or add it to .env) before running."
            )
        self.model = model
        self.name = name  # "user" | "assistant" — tags telemetry
        self.calls: list[dict[str, Any]] = []  # per-call telemetry for this client
        self._client = _get_client(key)

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSchema] | None = None,
    ) -> SimpleNamespace:
        """Return the (normalized) message from a Chat Completions response.

        Served from the response cache when an identical request was seen before.
        """
        global _call_seq
        key = _cache_key(self.model, messages, tools, MAX_TOKENS)
        if _cache_enabled():
            hit = _cache_load(key)
            if hit is not None:
                _call_seq += 1
                self.calls.append({
                    "seq": _call_seq, "role": self.name, "model": self.model,
                    "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                    "latency_ms": 0.0, "finish_reason": "cached", "cached": True,
                })
                return _to_message(hit)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": MAX_TOKENS,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        start = time.perf_counter()
        response = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        pt = getattr(usage, "prompt_tokens", 0) or 0
        ct = getattr(usage, "completion_tokens", 0) or 0
        _call_seq += 1
        self.calls.append({
            "seq": _call_seq, "role": self.name, "model": self.model,
            "prompt_tokens": pt, "completion_tokens": ct,
            "total_tokens": getattr(usage, "total_tokens", 0) or (pt + ct),
            "latency_ms": round(latency_ms, 1),
            "finish_reason": choice.finish_reason, "cached": False,
        })
        data = _normalize(choice.message)
        if _cache_enabled():
            _cache_store(key, data)
        return _to_message(data)


def make_clients() -> tuple[LLMClient, LLMClient]:
    """(user_client, assistant_client) with their respective default models."""
    return LLMClient(model=FAST_MODEL, name="user"), LLMClient(model=DEFAULT_MODEL, name="assistant")

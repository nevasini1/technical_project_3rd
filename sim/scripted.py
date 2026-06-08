"""A scripted, offline stand-in for LLMClient.

Returns a pre-baked sequence of messages (one per complete() call) in the exact
lightweight shape the agents consume. Used by the offline tests and by the web
UI's "Good"/"Bad" demo modes — no API key or network required.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any


def msg(content: str = "", tool_calls: list[tuple[str, dict[str, Any]]] | None = None) -> SimpleNamespace:
    """Build one fake response message. tool_calls is a list of (name, args)."""
    tcs = None
    if tool_calls:
        tcs = [
            SimpleNamespace(
                id=f"call_{i}",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
            for i, (name, args) in enumerate(tool_calls)
        ]
    return SimpleNamespace(content=content, tool_calls=tcs)


class ScriptedClient:
    """Returns a pre-baked sequence of messages, one per complete() call."""

    def __init__(self, script: list[SimpleNamespace]) -> None:
        self._script = list(script)
        self.model = "scripted"

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> SimpleNamespace:
        assert self._script, "ScriptedClient ran out of scripted responses"
        return self._script.pop(0)

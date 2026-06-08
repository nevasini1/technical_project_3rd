"""The User and Assistant agents.

Each agent owns its own OpenAI-format message list from its own point of view:
the Assistant sees the customer's lines as role="user"; the User sees the
agent's lines as role="user". Neither sees the other's system prompt. The User
never sees tool calls or the DB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .database import DB
from .llm import LLMClient
from .tools import CLOSE_CONVERSATION, assistant_tool_schemas, dispatch

# Cap on consecutive tool rounds within a single assistant turn (loop guard).
MAX_TOOL_ROUNDS = 8

END_CONVERSATION = "end_conversation"

_USER_END_TOOL = {
    "type": "function",
    "function": {
        "name": END_CONVERSATION,
        "description": (
            "Call this to end the conversation when your issue has been resolved "
            "or you have been told nothing more can be done. Provide a final "
            "message to the agent."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "satisfied": {"type": "boolean"},
                "reason": {"type": "string"},
                "final_message": {"type": "string"},
            },
            "required": ["satisfied", "reason", "final_message"],
        },
    },
}

_USER_SYSTEM = """You are a customer contacting a company's customer service chat.
Stay in character as the customer at all times. Speak naturally and briefly, one
message at a time. You do NOT know the company's internal systems or order
statuses; you only know your own situation, described below.

YOUR SITUATION (this is private to you):
{goal}

Behave like a real person: answer the agent's questions, provide details such as
order numbers when asked, and react to what the agent tells you. When your issue
is resolved, or the agent makes clear nothing further can be done, call the
end_conversation tool. Do not call it prematurely while progress is still being
made."""

_ASSISTANT_SYSTEM = """You are a helpful, professional customer service agent for
an online retailer. You have tools to look up and modify orders, payments,
returns, and shipments. Always ground your actions in tool results rather than
assumptions: look things up before acting, and never claim an action succeeded
unless the tool confirms it.

Guidelines:
- Verify the customer's claim with a tool before taking a consequential action
  (e.g. confirm an order's status before cancelling; confirm a duplicate charge
  before refunding).
- If the requested action is impossible, explain why and offer a concrete
  alternative.
- Keep messages concise and friendly. Ask for missing details (like an order id).
- When the issue is resolved or nothing more can be done, call close_conversation
  with a short closing message."""


@dataclass
class UserTurn:
    text: str
    ended: bool = False
    satisfied: bool = False
    reason: str = ""


@dataclass
class ToolCallRecord:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class AssistantTurn:
    text: str
    closed: bool = False
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class UserAgent:
    """Simulated customer driven by a hidden goal."""

    def __init__(self, client: LLMClient, goal: str) -> None:
        self.client = client
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": _USER_SYSTEM.format(goal=goal)}
        ]

    def respond(self, agent_message: str | None) -> UserTurn:
        if agent_message is None:
            # Kick-off: prompt the customer to open the conversation.
            self.messages.append(
                {"role": "user", "content": "[You are now connected to support. Send your opening message.]"}
            )
        else:
            self.messages.append({"role": "user", "content": agent_message})

        msg = self.client.complete(self.messages, tools=[_USER_END_TOOL])

        if msg.tool_calls:
            tc = next(
                (t for t in msg.tool_calls if t.function.name == END_CONVERSATION),
                msg.tool_calls[0],
            )
            args = _parse_args(tc.function.arguments)
            final = args.get("final_message", "") or (msg.content or "")
            self.messages.append({"role": "assistant", "content": final})
            return UserTurn(
                text=final,
                ended=True,
                satisfied=bool(args.get("satisfied", False)),
                reason=str(args.get("reason", "")),
            )

        text = msg.content or ""
        self.messages.append({"role": "assistant", "content": text})
        return UserTurn(text=text)


class AssistantAgent:
    """Customer service agent with DB tools + a close_conversation meta-tool."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.schemas = assistant_tool_schemas(include_close=True)
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": _ASSISTANT_SYSTEM}
        ]

    def respond(self, db: DB, customer_message: str) -> AssistantTurn:
        self.messages.append({"role": "user", "content": customer_message})
        records: list[ToolCallRecord] = []

        for _ in range(MAX_TOOL_ROUNDS):
            msg = self.client.complete(self.messages, tools=self.schemas)

            if not msg.tool_calls:
                text = msg.content or ""
                self.messages.append({"role": "assistant", "content": text})
                return AssistantTurn(text=text, tool_calls=records)

            # Record the assistant's tool-call message verbatim so the follow-up
            # tool results attach to the right call ids.
            self.messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )

            pending_close: str | None = None
            for tc in msg.tool_calls:
                name = tc.function.name
                args = _parse_args(tc.function.arguments)
                if name == CLOSE_CONVERSATION:
                    pending_close = args.get("closing_message", "")
                    result: dict[str, Any] = {"success": True, "closed": True}
                else:
                    result = dispatch(db, name, args)
                records.append(ToolCallRecord(name=name, args=args, result=result))
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )

            if pending_close is not None:
                return AssistantTurn(text=pending_close, closed=True, tool_calls=records)

        # Exhausted tool rounds without a user-facing message.
        return AssistantTurn(
            text="(I'm having trouble completing that right now.)",
            tool_calls=records,
        )


def _parse_args(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}

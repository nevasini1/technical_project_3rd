"""The conversation loop and the Trajectory it produces.

The loop alternates User -> Assistant, draining all tool calls within each
assistant turn, and records which termination condition fired. The resulting
Trajectory carries everything the reward function (and humans) need to inspect.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .agents import AssistantAgent, ToolCallRecord, UserAgent
from .database import DB, snapshot
from .llm import LLMClient
from .tasks import Task

DEFAULT_MAX_TURNS = 12


@dataclass
class Termination:
    reason: str  # "user_ended" | "assistant_closed" | "max_turns"
    turn: int
    satisfied: bool = False
    detail: str = ""


@dataclass
class Trajectory:
    task_id: str
    transcript: list[tuple[str, str]]  # (speaker, text), speaker in {customer, agent}
    tool_log: list[dict[str, Any]]  # {turn, name, args, result}
    termination: Termination
    initial_db: DB
    final_db: DB
    llm_calls: list[dict[str, Any]] = field(default_factory=list)


def run_task(
    task: Task,
    user_client: LLMClient,
    assistant_client: LLMClient,
    max_turns: int = DEFAULT_MAX_TURNS,
    verbose: bool = True,
) -> Trajectory:
    db = task.fresh_db()
    initial_db = snapshot(db)

    user = UserAgent(user_client, task.user_goal)
    assistant = AssistantAgent(assistant_client)

    transcript: list[tuple[str, str]] = []
    tool_log: list[dict[str, Any]] = []
    termination: Termination | None = None
    agent_message: str | None = None  # last thing the agent said to the customer

    for turn in range(1, max_turns + 1):
        # --- USER turn ---
        uturn = user.respond(agent_message)
        transcript.append(("customer", uturn.text))
        if verbose:
            _say("CUSTOMER", uturn.text)
        if uturn.ended:
            termination = Termination(
                reason="user_ended", turn=turn,
                satisfied=uturn.satisfied, detail=uturn.reason,
            )
            break

        # --- ASSISTANT turn (drains tool calls) ---
        aturn = assistant.respond(db, uturn.text)
        for rec in aturn.tool_calls:
            tool_log.append(_record_to_dict(turn, rec))
            if verbose:
                _show_tool(rec)
        transcript.append(("agent", aturn.text))
        if verbose:
            _say("AGENT", aturn.text)
        agent_message = aturn.text
        if aturn.closed:
            termination = Termination(reason="assistant_closed", turn=turn)
            break

    if termination is None:
        termination = Termination(reason="max_turns", turn=max_turns)

    # Collect per-call LLM telemetry from both clients (ScriptedClient has none).
    llm_calls = sorted(
        list(getattr(user_client, "calls", [])) + list(getattr(assistant_client, "calls", [])),
        key=lambda c: c.get("seq", 0),
    )

    return Trajectory(
        task_id=task.task_id,
        transcript=transcript,
        tool_log=tool_log,
        termination=termination,
        initial_db=initial_db,
        final_db=snapshot(db),
        llm_calls=llm_calls,
    )


def _record_to_dict(turn: int, rec: ToolCallRecord) -> dict[str, Any]:
    return {"turn": turn, "name": rec.name, "args": rec.args, "result": rec.result}


def _say(speaker: str, text: str) -> None:
    print(f"\n{speaker}: {text}")


def _show_tool(rec: ToolCallRecord) -> None:
    print(f"    → tool {rec.name}({rec.args}) -> {rec.result}")

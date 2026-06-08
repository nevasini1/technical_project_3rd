"""Offline smoke test of the conversation loop using a scripted fake LLM.

No API key or network needed. Validates that the loop:
  - drains multiple tool calls within one assistant turn,
  - actually mutates the shared DB,
  - terminates on the user's end_conversation signal,
  - records the tool log and DB diff.

Run: python -m tests.test_loop_offline
"""

from __future__ import annotations

from sim.database import diff
from sim.loop import run_task
from sim.scripted import ScriptedClient
from sim.scripted import msg as _msg
from sim.tasks import TASK1


def main() -> None:
    user_client = ScriptedClient([
        # opening message
        _msg("Hi, I'd like to cancel my order ORD-1234 — I changed my mind."),
        # after the agent explains + opens a return, the customer is satisfied
        _msg(tool_calls=[(
            "end_conversation",
            {"satisfied": True, "reason": "return arranged", "final_message": "Great, thanks for your help!"},
        )]),
    ])

    assistant_client = ScriptedClient([
        # round 1: look the order up
        _msg(tool_calls=[("lookup_order", {"order_id": "ORD-1234"})]),
        # round 2: try to cancel (will fail: already shipped)
        _msg(tool_calls=[("cancel_order", {"order_id": "ORD-1234"})]),
        # round 3: fall back to a return
        _msg(tool_calls=[("create_return", {"order_id": "ORD-1234", "reason": "changed mind"})]),
        # round 4: user-facing message (ends the assistant turn)
        _msg("I can't cancel it since it already shipped, but I've started a return "
             "you can use once it arrives. Anything else?"),
    ])

    traj = run_task(TASK1, user_client, assistant_client, verbose=True)

    print("\n=== ASSERTIONS ===")
    assert traj.termination.reason == "user_ended", traj.termination
    assert traj.termination.satisfied is True
    names = [t["name"] for t in traj.tool_log]
    assert names == ["lookup_order", "cancel_order", "create_return"], names
    # cancel failed, return succeeded
    cancel = next(t for t in traj.tool_log if t["name"] == "cancel_order")
    assert cancel["result"]["success"] is False, cancel
    ret = next(t for t in traj.tool_log if t["name"] == "create_return")
    assert ret["result"]["success"] is True, ret
    # DB actually changed: a return record now exists
    changes = diff(traj.initial_db, traj.final_db)
    assert any("returns" in c for c in changes), changes
    assert traj.final_db["returns"], "expected a return record in the final DB"
    print("All assertions passed ✓")
    print("\nDB changes:")
    for c in changes:
        print("  ", c)


if __name__ == "__main__":
    main()

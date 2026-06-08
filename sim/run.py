"""CLI runner: run a task end-to-end and print transcript, tool log, and DB diff.

Usage:
    python -m sim.run [task_id] [--max-turns N] [--quiet]

Requires ANTHROPIC_API_KEY in the environment.
"""

from __future__ import annotations

import argparse

from .database import diff
from .llm import make_clients
from .loop import run_task
from .reward import RewardBreakdown, compute_reward
from .tasks import ALL_TASKS


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a customer-service simulation task.")
    parser.add_argument("task_id", nargs="?", default="task1", choices=sorted(ALL_TASKS))
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--quiet", action="store_true", help="suppress live transcript")
    args = parser.parse_args()

    task = ALL_TASKS[args.task_id]
    print(f"=== Running {task.task_id}: {task.title} ===")
    print(f"Hidden user goal: {task.user_goal}\n")

    user_client, assistant_client = make_clients()
    traj = run_task(
        task,
        user_client=user_client,
        assistant_client=assistant_client,
        max_turns=args.max_turns,
        verbose=not args.quiet,
    )

    print("\n" + "=" * 60)
    print(f"TERMINATION: {traj.termination.reason} (turn {traj.termination.turn})")
    if traj.termination.reason == "user_ended":
        print(f"  satisfied={traj.termination.satisfied} reason={traj.termination.detail!r}")

    print("\nTOOL CALLS:")
    if not traj.tool_log:
        print("  (none)")
    for entry in traj.tool_log:
        print(f"  [turn {entry['turn']}] {entry['name']}({entry['args']}) -> {entry['result']}")

    print("\nDATABASE CHANGES:")
    changes = diff(traj.initial_db, traj.final_db)
    if not changes:
        print("  (no changes)")
    for change in changes:
        print(f"  {change}")

    print_reward(compute_reward(traj, task))
    print_llm_stats(traj.llm_calls)


def print_reward(reward: RewardBreakdown) -> None:
    print("\nREWARD:")
    print(f"  TOTAL = {reward.total}")
    print("  components:")
    for name, value in reward.components.items():
        print(f"    {name}: {value}")
    if reward.penalties:
        print("  penalties:")
        for name, value in reward.penalties.items():
            print(f"    -{value}  {name}")
    print("  reasons:")
    for reason in reward.reasons:
        print(f"    - {reason}")


def print_llm_stats(llm_calls) -> None:
    print("\nLLM USAGE:")
    if not llm_calls:
        print("  (no live LLM calls)")
        return
    cached = sum(1 for c in llm_calls if c["cached"])
    pt = sum(c["prompt_tokens"] for c in llm_calls)
    ct = sum(c["completion_tokens"] for c in llm_calls)
    tt = sum(c["total_tokens"] for c in llm_calls)
    wall = sum(c["latency_ms"] for c in llm_calls)
    print(f"  calls: {len(llm_calls)} ({cached} cached)")
    print(f"  tokens: prompt={pt} completion={ct} total={tt}")
    print(f"  LLM wall-time: {wall:.0f} ms (sum of call latencies)")


if __name__ == "__main__":
    main()

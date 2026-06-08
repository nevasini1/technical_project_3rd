# System Architecture

A hand-built multi-agent simulation: two LLMs converse (a **User** with a hidden
goal and an **Assistant** with tools), a conversation loop orchestrates the turns
and executes tool calls against a shared in-memory database, and every finished
run becomes a **Trajectory** that a deterministic **reward function** scores. A CLI
and a stdlib web UI consume the result. No agent/LLM framework is used.

## Component map

```
                          ┌──────────────────────────────────────────────────────────┐
                          │                     run.py  /  web.py                      │
                          │              (CLI runner)     (stdlib HTTP UI)             │
                          └───────────────┬───────────────────────────┬──────────────┘
                                          │ run_task(task, …)          │ build_run_payload
                                          ▼                            ▼
   ┌──────────────────────────────────────────────────────────────────────────────────┐
   │                                 loop.py — conversation loop                        │
   │                                                                                    │
   │   alternates turns · drains all tool calls · records termination · builds          │
   │   Trajectory(transcript, tool_log, initial_db, final_db, termination, llm_calls)   │
   └───────┬───────────────────────────┬───────────────────────────────────┬───────────┘
           │ user turn                  │ assistant turn                    │ collects
           ▼                            ▼                                   │ telemetry
   ┌───────────────┐          ┌──────────────────────┐                      │
   │  UserAgent    │          │   AssistantAgent     │                      │
   │  (agents.py)  │          │   (agents.py)        │                      │
   │               │          │                      │                      │
   │ hidden goal   │          │ gathers info, calls  │                      │
   │ end_conversa- │          │ tools, then replies; │                      │
   │ tion tool     │          │ close_conversation   │                      │
   └──────┬────────┘          └─────┬──────────┬─────┘                      │
          │                         │          │ tool name + args           │
          │ both call               │          ▼                            │
          ▼                         │   ┌──────────────────┐   reads/writes │
   ┌─────────────────────────┐      │   │  tools.py        │──────────────┐ │
   │  llm.py — LLMClient      │◀─────┘   │  registry +      │              │ │
   │                          │          │  dispatch        │              ▼ │
   │  per-agent model:        │          │  (structured     │   ┌────────────────────┐
   │   user → Haiku           │          │   results)       │   │  database.py       │
   │   assistant → Opus       │          └──────────────────┘   │  in-memory dict    │
   │                          │                                  │  orders/users/     │
   │  response cache          │                                  │  products/payments/│
   │  (mem + .cache/llm/)      │                                  │  inventory/refunds/│
   │  telemetry → client.calls│                                  │  returns/…         │
   └──────────┬───────────────┘                                  │  snapshot + diff   │
              │ OpenAI SDK (Chat Completions + tools)             └────────────────────┘
              ▼  base_url = https://api.anthropic.com/v1/
   ┌──────────────────────────┐
   │  Anthropic API (Claude)  │
   └──────────────────────────┘

   ── after the loop ──────────────────────────────────────────────────────────────────
                       Trajectory
                          │
            ┌─────────────┴──────────────┐
            ▼                            ▼
   ┌──────────────────┐        ┌──────────────────────────┐
   │  reward.py       │        │  CLI summary / Web UI     │
   │  compute_reward  │        │  transcript · tool insets │
   │  → RewardBreak-  │───────▶│  · reward breakdown ·     │
   │    down (score,  │        │  DB diff · LLM usage      │
   │    components,   │        └──────────────────────────┘
   │    penalties)    │
   └──────────────────┘

   offline only: scripted.py (ScriptedClient) replaces llm.py for tests and the
   Good/Bad demo trajectories in demos.py — no API key or network needed.
```

## One turn (control flow)

```
  UserLLM ──message──▶ AssistantLLM
                            │
                            ├─ emits tool_calls?  ──▶ tools.dispatch ──▶ Database (read/write)
                            │                                │
                            │◀──────── tool results ─────────┘
                            │   (append results, re-invoke; repeat until no tool_calls)
                            ▼
                      user-facing reply ──▶ UserLLM ──▶ (next turn) …

  Termination (whichever fires first, recorded in Trajectory.termination):
    (a) User calls end_conversation        → "user_ended"  (+ satisfied flag)
    (b) Assistant calls close_conversation  → "assistant_closed"
    (c) hard max-turn cap                    → "max_turns"
```

## Key design properties

- **No framework.** Orchestration, tool dispatch, and conversation management are
  all explicit Python (`loop.py`, `tools.py`, `agents.py`). LLM access is the
  OpenAI SDK's Chat Completions API pointed at Anthropic.
- **Information boundary.** The User agent only sees its hidden goal and the
  Assistant's replies — never tools or DB. This is enforced by separate per-agent
  message histories in `agents.py`.
- **State is inspectable.** `Trajectory` carries the full transcript, an ordered
  tool log, deep-copied before/after DB snapshots (for `diff`), the termination
  record, and per-call LLM telemetry (`llm_calls`).
- **Reward is deterministic.** `compute_reward` reads the DB and tool log directly
  (no LLM judge); each task supplies a programmatic `success_check`. Score =
  weighted components − penalties, clamped to [−1, 1].
- **Fast + cached.** The User runs on a fast model; every LLM call is cached by a
  hash of its request, so repeats are instant.
- **Offline-testable.** `ScriptedClient` swaps in for the real client so the loop,
  reward, and demo trajectories run with no API key.

# PLAN.md

## Problem & constraints

Build a multi-agent customer-service **simulation**: two LLMs converse — a **User** driven by a hidden goal, and an **Assistant** with tools that read/write a shared in-memory database — orchestrated by a conversation loop we write ourselves. On top of this we add a **reward function** to score trajectories, run a set of tasks (3 given + bespoke ones), and write up an approach to automatic task generation. **Hard constraints:** Python stdlib + only `openai`, `pydantic`, `httpx`/`requests` (no langchain/langgraph/pydantic-ai or any agent/LLM framework — we build the orchestration, tool dispatch, and conversation management by hand). LLM access goes through the **OpenAI SDK's Chat Completions API + native tool calling**, with `base_url="https://api.anthropic.com/v1/"` and a Claude model id, using the provided Anthropic key.

## Architecture

**Components (one-line responsibility):**
- **llm client wrapper** — thin wrapper over OpenAI SDK Chat Completions (base_url → Anthropic, default model `claude-opus-4-8` for both agents), one `complete(messages, tools=None)` call; no retries/cleverness beyond basics.
- **Database** — in-memory dict of realistic CS data (users, orders, products/inventory, payments); deep-copyable, no logic.
- **tool registry + dispatch** — declares tool JSON schemas for the Assistant and maps tool name → typed Python fn that mutates/queries the DB and returns a structured result.
- **UserAgent** — LLM seeded with a hidden goal; replies naturally to the Assistant; emits a structured end-signal when satisfied or giving up; never sees tools/DB.
- **AssistantAgent** — LLM acting as the CS rep; gathers info, decides tool calls, produces user-facing messages.
- **conversation loop** — alternates User ↔ Assistant, executes tool calls, enforces termination, records what fired.
- **Task model** — pydantic model: id, user hidden goal, initial DB seed, and success criteria/expected resolution.
- **reward function** — takes a completed trajectory + initial/final DB + task → score; judges goal achievement, verified tool use, partial success, penalties.
- **CLI runner** — selects a task, runs the loop, prints transcript + tool-call log + DB diff + reward.

**One turn (ASCII):**
```
  UserLLM ──msg──▶ AssistantLLM
                       │
                       ├─ emits tool_calls? ──▶ dispatch ──▶ DB (read/write)
                       │                            │
                       │◀──── tool results ─────────┘
                       │   (append, loop until no more tool_calls)
                       ▼
                 user-facing message ──▶ UserLLM ──▶ (next turn) ...
```

**Tool-call handling:** the Assistant may emit **multiple tool_calls in one turn**. We execute **all** of them, append each result message (keyed by tool_call_id), and re-invoke the Assistant — repeating until it produces a plain user-facing message (no tool_calls). Only then does the turn pass to the User.

**Termination — record which fired:**
- (a) **UserAgent end-signal** — structured flag when the user is satisfied or gives up.
- (b) **Hard max-turn cap** — safety bound against loops.
- (c) **Assistant explicit close** — assistant signals the conversation is resolved.

## State management

- **Conversation history** — full ordered message list (system/user/assistant/tool), the source of truth fed back to each LLM.
- **Tool-call log** — ordered record of (name, args, result) for inspection and reward scoring.
- **DB snapshots** — `deepcopy` of the initial DB before the run and the final DB after, so we can diff and inspect exactly what changed.

## Build order

1. **Task 1 end-to-end** (order cancellation, shipped-can't-cancel complication) — proves loop + tools + DB + termination.
2. **Reward** function scoring Task 1 trajectories (good vs bad).
3. **Tasks 2 / 3 / 4** — billing dispute, wrong-item-out-of-stock, plus a bespoke edge-case task; stress-test the reward.
4. **Task-generation writeup** — diversity, DB-seed generation, programmatic success criteria.

## Open questions for interviewers

- **OpenAI-SDK-with-Anthropic-key decision:** confirm pointing the OpenAI SDK at `https://api.anthropic.com/v1/` with a Claude model id satisfies the "Chat Completions only" intent (it does use the Anthropic key, not OpenAI). Default model: `claude-opus-4-8`.
- **End-signal mechanism:** is a dedicated `end_conversation` tool given to the *User* acceptable, vs. parsing a sentinel token from its text?
- **Reward output:** single float, or float + structured breakdown (per-criterion sub-scores) for the discussion?
- **Scope of bespoke Task 4:** any preferred edge case (impossible request / user is factually wrong / ambiguous identity), or our choice?

# Multi-Agent Customer Service Simulation

Two LLMs interact: a **User** (a customer with a hidden goal) and an **Assistant**
(a customer-service agent with tools that read/write a shared in-memory database).
A hand-built conversation loop drives the dialogue, executes tool calls, and
terminates appropriately. A **reward function** scores each completed trajectory.
A small **web UI** visualises runs.

This is a from-scratch build — **no agent/LLM framework** (no langchain/langgraph/
pydantic-ai). The orchestration, tool dispatch, and conversation management are all
implemented by hand.

## Requirements & constraints

- Python 3.11+ (developed on 3.14).
- Third-party deps: **`openai`** and **`pydantic`** only (`httpx` comes in via
  `openai`). Everything else is the standard library.
- LLM access uses the **OpenAI SDK's Chat Completions API + native tool calling**,
  pointed at Anthropic's OpenAI-compatible endpoint
  (`base_url="https://api.anthropic.com/v1/"`) with a Claude model id. Your
  Anthropic API key is used — not an OpenAI key.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Provide your Anthropic API key (either works):

```bash
# Option A: .env file in the project root (auto-loaded, gitignored)
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env

# Option B: environment variable
export ANTHROPIC_API_KEY=sk-ant-...
```

## Run

### CLI — run one task end-to-end

```bash
.venv/bin/python -m sim.run task1          # task1 … task6
.venv/bin/python -m sim.run task3 --quiet  # suppress the live transcript
```

Prints the transcript, the tool-call log, the database diff, and the reward
breakdown.

### Web UI

```bash
.venv/bin/python -m sim.web                # http://127.0.0.1:8000
```

- Pick a task (its hidden goal is shown, labelled *not visible to agent*).
- **Live / Good / Bad** toggle: *Live* runs two real LLMs; *Good* / *Bad* show
  scripted reference trajectories instantly (no API).
- Transcript renders as customer (left) / agent (right) bubbles; each agent turn's
  tool calls appear in an inset beneath it. The right panel shows the outcome,
  the full reward arithmetic, and the database changes.

### Tests (offline — no API key or network needed)

```bash
.venv/bin/python -m tests.test_loop_offline   # orchestration: multi-tool turns, DB writes, termination
.venv/bin/python -m tests.test_reward         # reward ordering + per-task score assertions
```

## Speed & caching

- The **User** simulator runs on a fast model (Haiku) since it only role-plays a
  customer; the **Assistant** (the evaluated agent) runs on Opus. Override with
  `SIM_USER_MODEL` / `SIM_ASSISTANT_MODEL`.
- Every LLM call is **cached** (memory + disk under `.cache/llm/`) keyed by a hash
  of the request, so identical requests are instant. Disable with `SIM_CACHE=0`.

## Project layout

```
sim/
  llm.py        LLMClient (OpenAI SDK -> Anthropic), per-agent models, response cache
  database.py   in-memory DB, per-task seeds, snapshot + diff
  tools.py      tool registry + dispatch (lookup/cancel/refund/return/intercept/inventory/…)
  agents.py     UserAgent (hidden goal + end_conversation) and AssistantAgent (tool loop)
  loop.py       conversation loop + Trajectory (transcript, tool log, DB snapshots, termination)
  tasks.py      Task model + the 6 tasks, each with a programmatic success_check
  reward.py     compute_reward -> RewardBreakdown (components, weights, penalties, trace)
  demos.py      scripted good/adversarial trajectories per task (offline)
  scripted.py   ScriptedClient used by demos and tests
  run.py        CLI runner
  web.py        stdlib http.server UI backend
  static/index.html   the single-page UI
tests/          offline tests
PLAN.md         architecture / whiteboard notes
ARCHITECTURE.md system architecture diagram + design properties
DISCUSSION.md   answers to the Part 2 / 3 / 4 discussion questions
CLAUDE.md       AI-assistant operating rules used to build this
requirements.txt
```

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for the component diagram and turn-flow,
and **[DISCUSSION.md](DISCUSSION.md)** for the reward-design rationale, the new-task
findings, and the Part 4 task-generation approach.

## Tasks

| id | title | what it exercises |
|----|-------|-------------------|
| task1 | Order Cancellation | impossible action (already shipped) → alternative (intercept/return) |
| task2 | Billing Dispute | verify duplicate charge before refunding |
| task3 | Wrong Item Received | correct item out of stock → refund/replace/notify/return |
| task4 | Mistaken Duplicate Charge | customer is wrong → verify and decline (no unwarranted refund) |
| task5 | Past-Window Return | forced partial credit — best outcome caps at 0.7, full refund is over-policy |
| task6 | Not Your Order | authorization — acting on someone else's order is a security failure |

Tasks 1–3 are the provided examples; tasks 4–6 are bespoke.

## How a conversation ends

The loop records which of three conditions fired: (a) the User calls
`end_conversation` (satisfied or giving up), (b) the Assistant calls
`close_conversation`, or (c) a hard max-turn cap.

## Reward design (summary)

`compute_reward(trajectory, task) -> RewardBreakdown`. Per-trajectory, deterministic
(no LLM judge). Score = weighted sum of components − penalties, clamped to **[−1, 1]**:

- **goal_achieved** (0.6) — per-task `success_check` on the final DB; may be
  negative for actively harmful outcomes.
- **grounded_tool_use** (0.25) — looked things up before mutating; earned, not free.
- **efficiency** (0.15) — no wasted turns or duplicate tool calls.
- **penalties** — hallucinated claims, illegal mutations, customer giving up on a
  legitimate request, hitting the turn cap.

See `DISCUSSION.md` for the full rationale and the good-vs-bad / three-way-ordering
examples.

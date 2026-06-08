# CLAUDE.md — AI agent instructions for this repo

This file documents the operating rules and conventions used while building this
project with an AI coding assistant. It is included per the submission requirements.

## Hard operating rules (followed throughout)

1. **No git writes.** Never run `git commit`, `git push`, or any git write command.
   The human commits manually.
2. **Dependencies are restricted.** Allowed: the Python standard library, `openai`,
   `pydantic`, and `httpx`/`requests`. **No** langchain/langgraph/pydantic-ai or any
   other agent/LLM/orchestration framework. This is a hard grading constraint — the
   orchestration, tool execution, and conversation management are built by hand.
3. **LLM access pattern.** Use the **OpenAI SDK's Chat Completions API + native tool
   calling** with `base_url="https://api.anthropic.com/v1/"` and a Claude model id,
   authenticated with the Anthropic API key. (Satisfies "OpenAI Chat Completions
   only" while using the Anthropic key.)
4. **Work in small vertical slices.** Before writing code for a new component,
   present a short plan and wait for explicit approval ("go").
5. **Small, readable, well-typed modules.** No cleverness.

## Conventions

- Keep modules single-purpose and typed; match the style of surrounding code.
- Tools are plain functions `fn(db, **args) -> dict` returning a structured result
  with at least a `success` flag; they are the only things that mutate the DB.
- The reward function is **deterministic** (no LLM judge): it reads the DB and the
  tool log directly. Text heuristics (e.g. hallucination detection) are kept
  conservative and documented as heuristics.
- Each task carries a programmatic `success_check`; reward components and penalties
  are weighted and inspectable (`RewardBreakdown`).
- Offline tests use a `ScriptedClient` (see `sim/scripted.py`) so they run with no
  API key or network. New behaviour should come with an offline assertion.

## Useful commands

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m sim.run task1            # run a task end-to-end (CLI)
.venv/bin/python -m sim.web                  # web UI at http://127.0.0.1:8000
.venv/bin/python -m tests.test_loop_offline  # orchestration test (offline)
.venv/bin/python -m tests.test_reward        # reward assertions (offline)
```

## Environment variables

- `ANTHROPIC_API_KEY` — required for live runs (also read from `.env`).
- `SIM_ASSISTANT_MODEL` / `SIM_USER_MODEL` — override the per-agent models.
- `SIM_CACHE=0` — disable the LLM response cache.

## Notes for future changes

- Don't introduce disallowed dependencies (rule 2) — it fails grading.
- Don't bind the reward to model judgement; keep it programmatic and reproducible.
- When adding a task: add a seed (`sim/database.py`), the `Task` + `success_check`
  (`sim/tasks.py`), good/adversarial fixtures (`sim/demos.py`), and an offline
  assertion (`tests/test_reward.py`).

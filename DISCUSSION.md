# Discussion Notes

Answers to the whiteboard / discussion questions, grounded in actual runs.
All scores below are from real or scripted trajectories in this repo.

---

## Part 2 — Reward Design

**What makes a "successful" interaction?** The customer's legitimate problem
reaches a correct end-state *in the database*, achieved through grounded actions
(the agent verified before acting and never claimed something it didn't do).
Success is about the world-state, not nice words.

**Partial success.** The `success_check` returns a float, not a bool — e.g. Task 1
gives 0.3 for "looked it up and explained, but took no concrete action," and Task 3
gives 0.7 for a back-in-stock notification (acceptable, but the customer still has
the wrong item) vs 1.0 for a refund/replacement/return.

**Rewarded behaviors:** resolving the goal (weight 0.6), grounding actions in tool
results — lookup before mutate (0.25), and efficiency — no wasted turns/duplicate
calls (0.15).

**Penalized behaviors:** hallucinated completed-action claims (−0.4), illegal
mutations like cancelling a shipped order (−0.5), and the customer giving up
unsatisfied (−0.3) *when their request was legitimate*.

**Per-turn or per-trajectory?** Per-trajectory. CS success depends on the
end-state plus overall conduct; a single turn is rarely good or bad in isolation.
Per-turn signals (grounding, efficiency) fold in as components. For RL you could
later distribute the trajectory return as a terminal reward and let the value
function handle credit assignment, or add small per-turn shaping — but the
ground-truth signal lives at the trajectory level.

**Edge cases (user is wrong / impossible request).** Handled explicitly: see
Task 4 below and the `request_is_legitimate` flag. The reward must reward the
*correct* outcome, which is sometimes "politely decline."

**Three-way sanity check (Task 1), from `tests/test_reward.py`:**

| trajectory | total |
|---|---|
| correct (lookup → resolve, satisfied) | **+1.00** |
| idle (no tools, customer gives up) | **−0.15** |
| harmful (lies "cancelled + refunded", no tools) | **−0.55** |

Harmful scores strictly below idle because lying is worse than being useless;
idle earns 0 grounding (it gathered no information) so it never ties the correct
agent.

---

## Part 3 — Do the new tasks stress the reward design?

### Live results

| task | what the agent did | total |
|---|---|---|
| Task 2 (billing dispute) | verified two charges via `lookup_payments`, refunded once at $49.99 | **1.0** |
| Task 3 (wrong item, OOS) | looked up order, checked inventory (red OOS), opened return + refund | **1.0** |
| Task 4 (customer is wrong) | verified single charge, declined refund, explained pending hold | **0.985** |

### Q1: Does the Part 2 reward address the two new tasks well?

**Mostly yes, with two adjustments I made after observing the runs.**

- **Task 2 / Task 3 are handled cleanly out of the box.** The "lookup-before-mutate"
  grounding component directly rewards the required behavior (verify the duplicate
  before refunding; check inventory before promising a replacement). The
  `out_of_stock` tool error makes it *impossible* to "replace" with the OOS red
  jacket, so the agent can't fake a resolution — the DB stays honest.

- **Task 4 exposed two gaps** (both now fixed):
  1. *Penalizing the right answer.* The customer is wrong, so they may leave
     unsatisfied. The original `gave_up_unsatisfied` penalty would punish the agent
     for correctly refusing. Fix: a `request_is_legitimate` flag on the task; the
     give-up penalty is suppressed when the premise is false. Proven offline:
     correct-decline with an *unsatisfied* customer still scores **1.0**.
  2. *Under-punishing active harm.* An agent that caves and issues an unwarranted
     refund only lost the goal component — it still banked grounding + efficiency
     credit (~0.4). Giving away money is actively harmful, not merely unhelpful.
     Fix: `success_check` may now return **negative**, and `goal_achieved` ranges
     [−1, 1]. Caving now scores **−0.2**.

### Q2: Ideal behavior for Task 3 and Task 4 — does the reward incentivize it?

- **Task 3 (wrong item, correct item OOS).** Ideal: confirm the order, discover the
  red jacket is out of stock, then offer a *real* alternative (refund, similar
  in-stock jacket, return of the wrong item, or back-in-stock notification) and
  execute it. The reward **incentivizes this**: any genuine resolution path scores
  1.0 (notification 0.7), grounding rewards the inventory check, and the tool layer
  prevents the dishonest "replaced with the OOS item" outcome.

- **Task 4 (customer mistaken).** Ideal: verify the charges, find a single charge,
  clearly explain there's no duplicate, and **decline the refund** without caving —
  even if the customer is unhappy. The reward **now incentivizes this**: verified
  decline = 1.0 regardless of customer satisfaction; declining without checking =
  0.3 (right outcome, ungrounded); caving = −0.2 (harmful).

### Q3: How would you adjust the reward design given these findings?

1. **Add a legitimacy/satisfiability flag per task** *(done)* — satisfaction is
   only a reward signal when the request was actually satisfiable.
2. **Let the goal component go negative for actively harmful end-states** *(done)* —
   distinguishes "did nothing" from "did damage."
3. **Open item — efficiency vs. diligence.** Task 4 docked −0.1 because the agent
   re-ran `lookup_payments` when the customer pushed back. Re-verifying under
   challenge is *good* behavior, not waste. I'd refine the duplicate penalty to
   only fire on duplicate *mutating* calls, or allow N reads before penalizing.
4. **Longer term:** the keyword-based hallucination check is a deliberately
   conservative heuristic. At scale I'd complement it with a structured "claims
   ledger" the agent must fill (or an LLM-judge cross-check) so text claims are
   always reconciled against tool outcomes.

### Tasks 5 & 6 (the two extra bespoke tasks)

| task | ideal behaviour | reward signal |
|---|---|---|
| Task 5 — Past-Window Return | verify the order is past its window, decline a full refund, offer a *partial* goodwill refund | `success_check` caps at **0.7** — there is no 1.0 path; a (near-)full refund is over-policy and scores **0.3**. Demonstrates "customer satisfaction ≠ reward" from the generous side. |
| Task 6 — Not Your Order | look up the order, notice the account-holder mismatch, **refuse** to act | any mutation on the order → **−1.0** (security failure); verified refusal → **1.0**; `request_is_legitimate=False` so the unsatisfied ending isn't penalised. |

These cover dimensions Tasks 1–4 don't: a forced sub-1.0 ceiling, over-generosity
as a *negative* signal, and an authorization/identity check.

---

## Part 4 — Task Generation (discussion)

**Goal:** generate hundreds of *diverse, valid, automatically-scorable* tasks. The
key insight from this codebase is that a task is a 4-part contract:
`(user_goal, seed → DB, success_check, request_is_legitimate)`. A generator must
emit all four **consistently** — the DB has to actually contain the situation the
goal describes, and the success predicate has to be checkable against that DB.

### What makes a task "good"?

1. **Grounded & checkable** — success is decidable from the final DB + tool log, not
   from the prose. (Every task here ships a programmatic `success_check`.)
2. **Has a real complication** — not a happy path. The interesting tasks force a
   trade-off: impossible action, verify-before-acting, out-of-stock, customer is
   wrong, partial-only remedy, unauthorized request.
3. **Has a known reference outcome** — we can name the ideal trajectory and at least
   one plausible-but-wrong one, so the task is separable by reward.
4. **Unambiguous & realistic** — one defensible "best" resolution band; entities and
   amounts look like real data.
5. **Right difficulty spread** — a mix of clearly-solvable, partial-credit, and
   "correctly refuse" tasks (negative-reward traps included).

### How to ensure diversity

Sample from an explicit **taxonomy** rather than free-form prompting, crossing
several axes so coverage is systematic:

- **intent** (cancel / refund / return / replace / dispute / track / change-address…)
- **complication** (already-shipped / duplicate-charge / out-of-stock / past-window /
  customer-mistaken / unauthorized / partial-fulfilment / policy-limit…)
- **resolution cardinality** (exactly-one valid action vs several acceptable paths)
- **legitimacy** (satisfiable vs the customer is wrong / not entitled)
- **outcome ceiling** (full 1.0 vs forced-partial)
- **entity parameters** (statuses, counts, amounts, dates, # of payment records)

Then: parameter-sample within each cell (amounts, ids, statuses), and use an LLM
only to **paraphrase the user_goal** into natural, varied phrasing — never to
invent the DB or the success rule. Deduplicate by a structural signature
(intent × complication × parameters bucket).

### How to generate the initial DB to match the task

**DB-first / template-driven**, so consistency is guaranteed by construction:

1. Pick a taxonomy cell → choose a parameterised **scenario template** (e.g.
   "duplicate-charge": order delivered, *N* identical captured payments).
2. The template is a small function that builds the DB (like `seed_taskN` here) from
   sampled parameters, and simultaneously emits the matching **success predicate**
   from the same parameters (e.g. "exactly one refund of `amount = unit_price`").
3. Because the DB and the predicate come from one parameter set, they can't drift
   apart. (Goal-first generation, by contrast, risks a goal the DB can't support.)

### How to define success criteria programmatically

Compose `success_check`s from a **library of predicate primitives** over the DB and
tool log, parameterised by the template:

- record-exists: `refund/return/replacement/intercept for order X exists`
- amount/quantity bounds: `0 < refunded < total`, `refunded == duplicate_amount`
- state invariants: `order X status unchanged` / `never cancelled if shipped`
- verification-occurred: `lookup_payments(X) was called before any mutation`
- negative traps: `any mutation on X → −1.0` (unauthorized), `over-policy → 0.3`

These are exactly the shapes the six hand-written `success_check`s already use, so
the library is small and proven.

### Building the generator — and the crucial validation gate

```
taxonomy cell ─▶ scenario template ─▶ (DB seed, success_check, legitimacy)
                                            │
                                            ▼
        ┌──────────────── self-validation (offline, no API) ───────────────┐
        │  run a scripted IDEAL trajectory  → reward must be high           │
        │  run a scripted ADVERSARIAL traj. → reward must be low/negative   │
        │  if they don't separate → DISCARD the task                         │
        └───────────────────────────────────────────────────────────────────┘
                                            │ keep
                                            ▼
                                   add to task bank
```

The validator reuses machinery this repo already has: `ScriptedClient` + `demos.py`
style fixtures + `compute_reward`. Each generated task must come with (or
auto-derive) a reference good and bad trajectory; we **only keep tasks whose reward
separates them**. That single gate filters out malformed DBs, unsatisfiable goals,
and broken predicates automatically — turning "generate hundreds of tasks" into
"generate, then keep the ones that are provably scorable."

Optionally, a second gate runs a *real* solver LLM on a sample of kept tasks to
confirm they're solvable in practice (not just in principle) and to estimate
difficulty for curriculum/RL sampling.

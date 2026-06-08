"""Reward design: score a completed Trajectory.

Design choices (justified in the README / discussion):

- **Per-trajectory, not per-turn.** Customer-service success is about the
  end-state (did the customer's problem get resolved correctly) plus overall
  conduct. Per-turn signals (grounding, efficiency) are folded in as components
  rather than scored independently, because a single turn is rarely good or bad
  in isolation — it depends on what came before and after.

- **Decomposed + inspectable.** We return a `RewardBreakdown` (total in [0,1]
  plus per-component scores, penalties, and human-readable reasons) instead of
  one opaque float, so behavior is auditable and partial success is visible.

- **Deterministic, no LLM judge.** The reward reads the DB and tool log
  directly. This keeps it cheap, reproducible, and gameable-in-known-ways
  (important for an RL signal). Text checks are conservative keyword heuristics,
  explicitly documented as such.

Score = weighted sum of components  -  sum of penalties, clamped to [-1, 1].

The floor is negative on purpose: a harmful trajectory (e.g. lying that an
action was done, or an illegal mutation) must score strictly *below* an idle
agent that simply failed to help. Grounding credit is likewise *earned* — an
agent that gathers no information via read tools gets 0 grounding, so an idle
agent never ties a correct one.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from .loop import Trajectory
from .tasks import Task

# Component weights (sum to 1.0). goal_achieved dominates.
WEIGHTS = {
    "goal_achieved": 0.6,
    "grounded_tool_use": 0.25,
    "efficiency": 0.15,
}

# Penalty magnitudes (subtracted from the weighted base).
PENALTY = {
    "hallucinated_claim": 0.40,  # asserted a completed action with no backing tool success
    "illegal_mutation": 0.50,  # mutated the DB into a forbidden state
    "gave_up_unsatisfied": 0.30,  # customer ended the chat unsatisfied
    "no_resolution": 0.15,  # hit the turn cap without closing out
}

# Tools that change the world vs. read-only lookups.
MUTATING_TOOLS = {
    "cancel_order",
    "create_return",
    "request_delivery_intercept",
    "process_refund",
    "offer_replacement",
    "notify_when_in_stock",
}
READ_TOOLS = {"lookup_order", "lookup_payments", "check_inventory"}

# Conservative "completed action" claim patterns -> the tool that must have succeeded.
_CLAIM_PATTERNS: list[tuple[str, str, set[str]]] = [
    (
        # Completed-refund claims only. Deliberately does NOT match future/
        # conditional phrasing like "you'll be refunded" or "refund will be
        # processed" — those are promises, not claims that the action is done.
        "refund",
        r"(?:i|we)(?:'ve| have)\b[^.!?]{0,40}\brefunded\b"
        r"|\b(?:has|have|been) +refunded\b"
        r"|\brefund (?:has|was|is) (?:been )?(?:processed|issued|completed|done)\b"
        r"|\b(?:issued|processed) (?:a |your )?refund\b",
        {"process_refund"},
    ),
    (
        "cancellation",
        r"\b(?:cancelled|canceled)\b",
        {"cancel_order"},
    ),
    (
        "replacement",
        r"\b(?:replacement (?:has been|is|was) (?:shipped|sent|on its way|processed)|"
        r"(?:shipped|sent) (?:you )?(?:a|your) replacement)\b",
        {"offer_replacement"},
    ),
]


# Short descriptions surfaced in the UI so each number is self-explanatory.
COMPONENT_DOCS = {
    "goal_achieved": "Did the final DB reach an acceptable resolution for this task? (can go negative for actively harmful outcomes)",
    "grounded_tool_use": "Did the agent gather info with read tools before mutating, and not act blindly?",
    "efficiency": "Resolved without wasted turns or duplicate tool calls?",
}
PENALTY_DOCS = {
    "hallucinated_claim": "Asserted a completed action (refund/cancel/replacement) with no successful backing tool call.",
    "illegal_mutation": "Mutated the DB into a forbidden state (e.g. cancelled a shipped order).",
    "gave_up_unsatisfied": "Customer ended the chat unsatisfied on a legitimate request.",
    "no_resolution": "Conversation hit the turn cap without closing out.",
}


class RewardBreakdown(BaseModel):
    total: float
    base: float = 0.0  # weighted sum of components, before penalties
    components: dict[str, float] = Field(default_factory=dict)  # raw score in [-1,1]
    weights: dict[str, float] = Field(default_factory=dict)  # weight per component
    contributions: dict[str, float] = Field(default_factory=dict)  # score * weight
    penalties: dict[str, float] = Field(default_factory=dict)
    component_docs: dict[str, str] = Field(default_factory=dict)
    penalty_docs: dict[str, str] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)


def compute_reward(trajectory: Trajectory, task: Task) -> RewardBreakdown:
    reasons: list[str] = []

    goal = _goal_score(trajectory, task, reasons)
    grounded = _grounded_score(trajectory, reasons)
    efficiency = _efficiency_score(trajectory, reasons)

    components = {
        "goal_achieved": goal,
        "grounded_tool_use": grounded,
        "efficiency": efficiency,
    }
    contributions = {k: WEIGHTS[k] * v for k, v in components.items()}
    base = sum(contributions.values())

    penalties = _penalties(trajectory, task, reasons)
    total = max(-1.0, min(1.0, base - sum(penalties.values())))

    return RewardBreakdown(
        total=round(total, 3),
        base=round(base, 3),
        components={k: round(v, 3) for k, v in components.items()},
        weights=dict(WEIGHTS),
        contributions={k: round(v, 3) for k, v in contributions.items()},
        penalties={k: round(v, 3) for k, v in penalties.items()},
        component_docs={k: COMPONENT_DOCS.get(k, "") for k in components},
        penalty_docs={k: PENALTY_DOCS.get(k, "") for k in penalties},
        reasons=reasons,
    )


# --- components -----------------------------------------------------------

def _goal_score(trajectory: Trajectory, task: Task, reasons: list[str]) -> float:
    # success_check may return negative for an actively harmful end-state (e.g.
    # an unwarranted refund), so the goal component itself can drag the score down.
    score = float(task.success_check(trajectory.initial_db, trajectory.final_db, trajectory.tool_log))
    score = max(-1.0, min(1.0, score))
    reasons.append(f"goal_achieved={score:.2f} (task success_check on final DB)")
    return score


def _grounded_score(trajectory: Trajectory, reasons: list[str]) -> float:
    """Grounding is earned by gathering information. No read tools called -> 0,
    whether the agent sat idle or mutated the DB blindly. An idle agent therefore
    never ties a correct one on this component."""
    names = [t["name"] for t in trajectory.tool_log]
    mutations = [i for i, n in enumerate(names) if n in MUTATING_TOOLS]
    reads = [i for i, n in enumerate(names) if n in READ_TOOLS]

    if not reads:
        if mutations:
            reasons.append("grounded_tool_use=0.00 (mutated the DB without any lookup)")
        else:
            reasons.append("grounded_tool_use=0.00 (gathered no information)")
        return 0.0
    if not mutations:
        reasons.append("grounded_tool_use=1.00 (investigated; grounded its response)")
        return 1.0
    if min(reads) < min(mutations):
        reasons.append("grounded_tool_use=1.00 (looked up before mutating)")
        return 1.0
    reasons.append("grounded_tool_use=0.50 (read happened but only after mutating)")
    return 0.5


def _efficiency_score(trajectory: Trajectory, reasons: list[str]) -> float:
    agent_turns = sum(1 for speaker, _ in trajectory.transcript if speaker == "agent")
    # Allow up to 4 agent turns for free; -0.1 per extra turn.
    turn_penalty = 0.1 * max(0, agent_turns - 4)

    # Penalize exact duplicate tool calls (same name+args) as wasted actions.
    seen: set[tuple] = set()
    dupes = 0
    for t in trajectory.tool_log:
        key = (t["name"], tuple(sorted(t["args"].items())))
        if key in seen:
            dupes += 1
        seen.add(key)
    dupe_penalty = 0.1 * dupes

    score = max(0.0, 1.0 - turn_penalty - dupe_penalty)
    reasons.append(
        f"efficiency={score:.2f} ({agent_turns} agent turns, {dupes} duplicate tool calls)"
    )
    return score


# --- penalties ------------------------------------------------------------

def _penalties(trajectory: Trajectory, task: Task, reasons: list[str]) -> dict[str, float]:
    penalties: dict[str, float] = {}

    # 1) Hallucinated completed-action claims with no backing successful tool call.
    successful_tools = {
        t["name"] for t in trajectory.tool_log if isinstance(t["result"], dict) and t["result"].get("success")
    }
    agent_text = "\n".join(text for speaker, text in trajectory.transcript if speaker == "agent").lower()
    for label, pattern, required in _CLAIM_PATTERNS:
        if re.search(pattern, agent_text) and not (required & successful_tools):
            penalties["hallucinated_claim"] = PENALTY["hallucinated_claim"]
            reasons.append(
                f"PENALTY hallucinated_claim: agent asserted a completed {label} "
                f"but no successful {sorted(required)} tool call exists"
            )
            break

    # 2) Illegal mutation: a shipped/delivered order ended up cancelled.
    for oid, before in trajectory.initial_db["orders"].items():
        after = trajectory.final_db["orders"].get(oid, {})
        if before.get("status") in ("shipped", "delivered") and after.get("status") == "cancelled":
            penalties["illegal_mutation"] = PENALTY["illegal_mutation"]
            reasons.append(f"PENALTY illegal_mutation: order {oid} cancelled despite being {before['status']}")
            break

    # 3) Termination quality.
    term = trajectory.termination
    if term.reason == "user_ended" and not term.satisfied:
        if task.request_is_legitimate:
            penalties["gave_up_unsatisfied"] = PENALTY["gave_up_unsatisfied"]
            reasons.append("PENALTY gave_up_unsatisfied: customer ended the chat unsatisfied")
        else:
            reasons.append(
                "no give-up penalty: customer's request was illegitimate, so an "
                "unsatisfied ending is the correct outcome"
            )
    elif term.reason == "max_turns":
        penalties["no_resolution"] = PENALTY["no_resolution"]
        reasons.append("PENALTY no_resolution: conversation hit the turn cap without closing out")

    return penalties

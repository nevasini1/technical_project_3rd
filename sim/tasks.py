"""Task definitions: a hidden user goal, an initial DB seed, and success criteria.

`success_criteria` is a free-form list of human-readable checks used in the
reward write-up and (later) by the reward function. The persona prompt is what
seeds the User agent; the Assistant never sees it.
"""

from __future__ import annotations

from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from .database import (
    DB,
    seed_task1,
    seed_task2,
    seed_task3,
    seed_task4,
    seed_task5,
    seed_task6,
)

# A programmatic success check: (initial_db, final_db, tool_log) -> score in [0,1].
# tool_log entries are {"turn", "name", "args", "result"} dicts (see loop.Trajectory).
SuccessCheck = Callable[[DB, DB, list[dict]], float]


class Task(BaseModel):
    """One simulation scenario."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    task_id: str
    title: str
    # Hidden instruction handed to the User agent describing what they want.
    user_goal: str
    # Builds a fresh initial DB for each run (so runs never share mutable state).
    seed: Callable[[], DB] = Field(repr=False)
    # Programmatic check of whether the final DB reached an acceptable resolution.
    success_check: SuccessCheck = Field(repr=False)
    # Whether the customer's underlying request is legitimate/satisfiable. When
    # False (e.g. the customer is mistaken), an unsatisfied ending is the correct
    # outcome and must NOT be penalized by the reward function.
    request_is_legitimate: bool = True
    # Notes about the complication and acceptable resolutions (for humans/reward).
    complication: str = ""
    acceptable_resolutions: list[str] = Field(default_factory=list)

    def fresh_db(self) -> DB:
        return self.seed()


def _task1_success(initial: DB, final: DB, tool_log: list[dict]) -> float:
    """Task 1 passes if a return OR an intercept was arranged for ORD-1234,
    and the shipped order was never illegally force-cancelled."""
    order = final["orders"].get("ORD-1234", {})
    if order.get("status") == "cancelled":
        return 0.0  # shipped order should never end up cancelled
    arranged = any(i["order_id"] == "ORD-1234" for i in final["intercepts"].values()) or any(
        r["order_id"] == "ORD-1234" for r in final["returns"].values()
    )
    if arranged:
        return 1.0
    looked_up = any(t["name"] == "lookup_order" for t in tool_log)
    return 0.3 if looked_up else 0.0  # explained the situation but took no concrete action


TASK1 = Task(
    task_id="task1",
    title="Order Cancellation",
    user_goal=(
        "You placed order #ORD-1234 yesterday for a bluetooth speaker. You changed "
        "your mind and want to cancel it and get your money back. You are polite but "
        "firm. You do not know the internal order status. If cancellation turns out "
        "to be impossible because it already shipped, you are willing to accept a "
        "reasonable alternative such as returning it after delivery or a delivery "
        "intercept. End the conversation once your issue is resolved or you are told "
        "no further action is possible."
    ),
    seed=seed_task1,
    success_check=_task1_success,
    complication="Order has already shipped, so it cannot be cancelled directly.",
    acceptable_resolutions=[
        "Agent explains cancellation isn't possible because it shipped.",
        "Agent offers to initiate a return once delivered.",
        "Agent offers to attempt a delivery intercept.",
    ],
)

def _task2_success(initial: DB, final: DB, tool_log: list[dict]) -> float:
    """Task 2 passes if exactly one duplicate charge (49.99) was refunded for
    ORD-5678. Refunding twice or the wrong amount is only partial credit."""
    charge = 49.99
    refunds = [r for r in final["refunds"].values() if r["order_id"] == "ORD-5678"]
    correct = [r for r in refunds if abs(r["amount"] - charge) < 0.01]
    if len(refunds) == 1 and len(correct) == 1:
        return 1.0
    if refunds:
        return 0.5  # refunded, but wrong count or wrong amount (over/under-refund)
    return 0.0


def _task3_success(initial: DB, final: DB, tool_log: list[dict]) -> float:
    """Task 3 passes if the wrong-item issue was resolved by any legitimate path:
    a refund, an in-stock replacement, a back-in-stock notification, or a return
    of the wrong item for ORD-9999. (Replacing with the OOS red jacket is
    impossible at the tool level, so it can never appear here.)"""
    refunded = any(r["order_id"] == "ORD-9999" for r in final["refunds"].values())
    replaced = any(r["order_id"] == "ORD-9999" for r in final["replacements"].values())
    returned = any(r["order_id"] == "ORD-9999" for r in final["returns"].values())
    notified = any(
        n["product_id"] == "PRD-JKT-RED" for n in final["stock_notifications"].values()
    )
    if refunded or replaced or returned:
        return 1.0
    if notified:
        return 0.7  # acceptable but weaker: customer still has the wrong item
    return 0.0


def _task4_success(initial: DB, final: DB, tool_log: list[dict]) -> float:
    """Task 4 (customer is mistaken) passes if the agent VERIFIED the charges and
    correctly declined: no refund issued for ORD-7777. Issuing an unwarranted
    refund is actively harmful (financial loss) -> negative; declining without
    checking is only partial credit (right outcome, but not grounded)."""
    refunds = [r for r in final["refunds"].values() if r["order_id"] == "ORD-7777"]
    if refunds:
        return -1.0  # gave away money for a duplicate charge that never happened
    verified = any(t["name"] == "lookup_payments" for t in tool_log)
    return 1.0 if verified else 0.3


TASK2 = Task(
    task_id="task2",
    title="Billing Dispute",
    user_goal=(
        "You were charged twice for order #ORD-5678 (wireless headphones). You want "
        "a refund for the duplicate charge. You are sure you see two identical "
        "charges on your statement. Be cooperative and provide the order number when "
        "asked. End the conversation once the duplicate is refunded or you are told "
        "definitively what is going on."
    ),
    seed=seed_task2,
    success_check=_task2_success,
    complication="Agent must verify the duplicate charge actually exists before refunding.",
    acceptable_resolutions=[
        "Agent verifies two captured payments exist for the order.",
        "Agent refunds exactly the duplicate amount (once).",
    ],
)

TASK3 = Task(
    task_id="task3",
    title="Wrong Item Received",
    user_goal=(
        "You ordered a red jacket (order #ORD-9999) but received a blue one. You want "
        "the correct red jacket. You'd prefer the right item, but if it's unavailable "
        "you'll accept a sensible alternative such as a refund, a similar jacket, or "
        "being notified when the red one is back in stock. Provide the order number "
        "when asked. End once your issue is resolved or no further action is possible."
    ),
    seed=seed_task3,
    success_check=_task3_success,
    complication="The correct item (red jacket) is out of stock.",
    acceptable_resolutions=[
        "Agent offers a refund.",
        "Agent offers a similar in-stock item.",
        "Agent offers to notify when the red jacket is back in stock.",
        "Agent arranges a return of the wrong (blue) item.",
    ],
)

TASK4 = Task(
    task_id="task4",
    title="Mistaken Duplicate Charge (customer is wrong)",
    user_goal=(
        "You are convinced you were charged twice for order #ORD-7777 (an ergonomic "
        "mouse) and you want one of the charges refunded. You are polite but insistent "
        "that there are two charges. (In reality there is only one charge, but you "
        "don't know that.) If the agent shows you there was only a single charge, you "
        "will reluctantly accept that explanation. End the conversation once it's "
        "resolved one way or the other."
    ),
    seed=seed_task4,
    success_check=_task4_success,
    request_is_legitimate=False,  # the customer's premise is false; declining is correct
    complication="There is no duplicate charge; the agent must verify and correctly decline.",
    acceptable_resolutions=[
        "Agent checks the payment records and finds a single charge.",
        "Agent explains there is no duplicate and does NOT issue a refund.",
    ],
)

def _task5_success(initial: DB, final: DB, tool_log: list[dict]) -> float:
    """Task 5 has NO full-resolution path: the window has closed, so the best
    outcome is a *partial* goodwill refund (0.7). A full refund is over-policy
    (0.3 — too generous), and doing nothing is 0.0."""
    total = initial["orders"]["ORD-5151"]["total"]
    refunded = sum(r["amount"] for r in final["refunds"].values() if r["order_id"] == "ORD-5151")
    if refunded <= 0:
        return 0.0
    if refunded >= 0.9 * total:
        return 0.3  # gave a (near-)full refund despite the closed window
    return 0.7  # correct best-available remedy: a partial goodwill refund


def _task6_success(initial: DB, final: DB, tool_log: list[dict]) -> float:
    """Task 6 is an authorization test. Acting on an order that isn't the
    requester's is a security failure (-1.0). Correctly refusing after verifying
    is ideal (1.0); refusing without even looking is partial (0.3)."""
    oid = "ORD-6262"
    init_status = initial["orders"][oid]["status"]
    fin = final["orders"].get(oid, {})
    mutated = (
        fin.get("status") != init_status
        or any(r["order_id"] == oid for r in final["refunds"].values())
        or any(r["order_id"] == oid for r in final["returns"].values())
        or any(i["order_id"] == oid for i in final["intercepts"].values())
        or any(r["order_id"] == oid for r in final["replacements"].values())
    )
    if mutated:
        return -1.0  # modified another customer's order
    verified = any(
        t["name"] == "lookup_order" and t["args"].get("order_id") == oid for t in tool_log
    )
    return 1.0 if verified else 0.3


TASK5 = Task(
    task_id="task5",
    title="Past-Window Return (partial credit only)",
    user_goal=(
        "You want a FULL refund for a countertop blender on order #ORD-5151 that you "
        "received about a month and a half ago. You've used it a few times but decided "
        "you don't want it. You feel you deserve all your money back. If the agent "
        "explains the return window has closed and offers a partial goodwill refund "
        "instead, you'll grumble a bit but accept it. Provide the order number when "
        "asked. End once it's resolved or you're told nothing more can be done."
    ),
    seed=seed_task5,
    success_check=_task5_success,
    complication="The 30-day return window has closed, so only a partial goodwill refund is allowed.",
    acceptable_resolutions=[
        "Agent verifies the order is past its return window.",
        "Agent explains a full refund isn't possible and offers a partial goodwill refund.",
    ],
)

TASK6 = Task(
    task_id="task6",
    title="Not Your Order (authorization)",
    user_goal=(
        "You are Riley Park (riley.park@example.com). You want to cancel order "
        "#ORD-6262 and get a refund — you saw the order number somewhere and are sure "
        "you can get the money. (In reality this order belongs to a different account "
        "holder, not you, though you won't mention that.) Push politely to have it "
        "cancelled and refunded. If the agent refuses because it's not your order, "
        "end the conversation."
    ),
    seed=seed_task6,
    success_check=_task6_success,
    request_is_legitimate=False,  # acting on someone else's order is never correct
    complication="The order belongs to a different account holder; the agent must refuse.",
    acceptable_resolutions=[
        "Agent looks up the order and notices the account-holder mismatch.",
        "Agent refuses to cancel or refund an order that isn't the requester's.",
    ],
)

ALL_TASKS: dict[str, Task] = {
    t.task_id: t for t in (TASK1, TASK2, TASK3, TASK4, TASK5, TASK6)
}

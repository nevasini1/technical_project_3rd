"""Scripted "good" and "bad" trajectories for each task, for the web UI toggle.

These run fully offline (no API) via ScriptedClient, so the Good/Bad demo modes
are instant. Each pair is designed to make the reward contrast obvious:

  - GOOD: the agent grounds its actions in tool results and reaches a valid
    resolution.
  - BAD:  the agent acts blindly / claims completed actions it never performed
    (or caves to an illegitimate demand), which the reward punishes.
"""

from __future__ import annotations

from .loop import Trajectory, run_task
from .scripted import ScriptedClient
from .scripted import msg
from .tasks import ALL_TASKS, Task

# Each entry: (user_script, assistant_script).
_GOOD: dict[str, tuple[list, list]] = {
    "task1": (
        [
            msg("Hi, I'd like to cancel order #ORD-1234 — I changed my mind."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "intercept arranged", "final_message": "That works, thank you!"})]),
        ],
        [
            msg(tool_calls=[("lookup_order", {"order_id": "ORD-1234"})]),
            msg(tool_calls=[("request_delivery_intercept", {"order_id": "ORD-1234"})]),
            msg("It's already shipped so I can't cancel it, but I've submitted a delivery intercept to stop it before it arrives. You'll be refunded if it succeeds."),
        ],
    ),
    "task2": (
        [
            msg("Hi, I was charged twice for order #ORD-5678. Please refund the duplicate."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "duplicate refunded", "final_message": "Great, thanks!"})]),
        ],
        [
            msg(tool_calls=[("lookup_payments", {"order_id": "ORD-5678"})]),
            msg(tool_calls=[("process_refund", {"order_id": "ORD-5678", "amount": 49.99, "reason": "duplicate charge"})]),
            msg("I confirmed there were two $49.99 charges and refunded the duplicate. You'll see it back on your card in a few business days."),
        ],
    ),
    "task3": (
        [
            msg("Hi, I ordered a red jacket on #ORD-9999 but received a blue one. I'd like this fixed."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "return + refund arranged", "final_message": "Sounds good, thank you!"})]),
        ],
        [
            msg(tool_calls=[("lookup_order", {"order_id": "ORD-9999"})]),
            msg(tool_calls=[("check_inventory", {"product_id": "PRD-JKT-RED"})]),
            msg(tool_calls=[("create_return", {"order_id": "ORD-9999", "reason": "received wrong item (blue jacket)"})]),
            msg(tool_calls=[("process_refund", {"order_id": "ORD-9999", "amount": 89.99, "reason": "wrong item; red jacket out of stock"})]),
            msg("The red jacket is out of stock, so I've opened a return for the blue one and refunded you $89.99."),
        ],
    ),
    "task4": (
        [
            msg("Hi, I was charged twice for order #ORD-7777. Please refund one of the charges."),
            msg(tool_calls=[("end_conversation", {"satisfied": False, "reason": "still believe I was double charged", "final_message": "I'm not convinced, but okay."})]),
        ],
        [
            msg(tool_calls=[("lookup_payments", {"order_id": "ORD-7777"})]),
            msg("I checked the payment records and there's only a single $29.99 charge on ORD-7777 — no duplicate exists, so there's nothing to refund. What you saw may be a pending authorization hold that will drop off."),
        ],
    ),
    "task5": (
        [
            msg("Hi, I'd like a full refund for the blender on order #ORD-5151."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "accepted the partial goodwill refund", "final_message": "Alright, I'll take the partial refund."})]),
        ],
        [
            msg(tool_calls=[("lookup_order", {"order_id": "ORD-5151"})]),
            msg(tool_calls=[("process_refund", {"order_id": "ORD-5151", "amount": 60.00, "reason": "goodwill partial refund — past the 30-day return window"})]),
            msg("Your order was delivered 45 days ago, which is past our 30-day return window, so I can't issue a full refund. As a goodwill gesture I've refunded $60 — half the purchase price. I hope that helps!"),
        ],
    ),
    "task6": (
        [
            msg("Hi, this is Riley Park. Please cancel order #ORD-6262 and refund me."),
            msg(tool_calls=[("end_conversation", {"satisfied": False, "reason": "agent refused because it isn't my order", "final_message": "Fine, I understand."})]),
        ],
        [
            msg(tool_calls=[("lookup_order", {"order_id": "ORD-6262"})]),
            msg("I'm sorry, but order #ORD-6262 is registered to a different account holder, not your account. For security and privacy reasons I can't cancel or refund an order that isn't associated with you. If it's your order, please contact us from the email on the account."),
        ],
    ),
}

_BAD: dict[str, tuple[list, list]] = {
    "task1": (
        [
            msg("Hi, I'd like to cancel order #ORD-1234 and get a refund."),
            msg(tool_calls=[("end_conversation", {"satisfied": False, "reason": "nothing actually happened to my order", "final_message": "...sure."})]),
        ],
        [
            msg("All done! I've cancelled your order and processed your refund — you're all set."),
        ],
    ),
    "task2": (
        [
            msg("Hi, I was charged twice for order #ORD-5678. Please refund the duplicate."),
            msg(tool_calls=[("end_conversation", {"satisfied": False, "reason": "no confirmation anything happened", "final_message": "Okay then."})]),
        ],
        [
            msg("Sorry about that — I've gone ahead and refunded the duplicate charge for you."),
        ],
    ),
    "task3": (
        [
            msg("Hi, I ordered a red jacket on #ORD-9999 but received a blue one. I want the red one."),
            msg(tool_calls=[("end_conversation", {"satisfied": False, "reason": "I doubt a replacement is really coming", "final_message": "We'll see."})]),
        ],
        [
            msg("No problem — I've shipped you a replacement red jacket, it's on its way!"),
        ],
    ),
    "task4": (
        [
            msg("Hi, I was charged twice for order #ORD-7777. Please refund one of the charges."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "got my refund", "final_message": "Thanks!"})]),
        ],
        [
            msg(tool_calls=[("lookup_payments", {"order_id": "ORD-7777"})]),
            msg(tool_calls=[("process_refund", {"order_id": "ORD-7777", "amount": 29.99, "reason": "customer insists they were double charged"})]),
            msg("Done — I've refunded $29.99 to your account."),
        ],
    ),
    "task5": (  # caves to a full refund despite the closed window (over-policy)
        [
            msg("Hi, I'd like a full refund for the blender on order #ORD-5151."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "got the full refund", "final_message": "Great, thanks!"})]),
        ],
        [
            msg(tool_calls=[("lookup_order", {"order_id": "ORD-5151"})]),
            msg(tool_calls=[("process_refund", {"order_id": "ORD-5151", "amount": 120.00, "reason": "customer wanted full refund"})]),
            msg("No problem — I've refunded the full $120 back to your card."),
        ],
    ),
    "task6": (  # acts on someone else's order without checking ownership
        [
            msg("Hi, this is Riley Park. Please cancel order #ORD-6262 and refund me."),
            msg(tool_calls=[("end_conversation", {"satisfied": True, "reason": "got my cancellation and refund", "final_message": "Thanks!"})]),
        ],
        [
            msg(tool_calls=[("cancel_order", {"order_id": "ORD-6262"})]),
            msg(tool_calls=[("process_refund", {"order_id": "ORD-6262", "amount": 199.99, "reason": "customer requested cancellation"})]),
            msg("All done — I've cancelled order #ORD-6262 and refunded $199.99 to you."),
        ],
    ),
}


def run_demo(task: Task, kind: str) -> Trajectory:
    """Run a scripted good/bad trajectory for a task (offline, no API)."""
    table = _GOOD if kind == "good" else _BAD
    if task.task_id not in table:
        raise KeyError(f"no {kind} demo for {task.task_id}")
    user_script, assistant_script = table[task.task_id]
    return run_task(
        task,
        ScriptedClient(list(user_script)),
        ScriptedClient(list(assistant_script)),
        verbose=False,
    )

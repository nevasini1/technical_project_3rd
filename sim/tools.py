"""Tool registry + dispatch.

Each tool is a plain function `fn(db, **args) -> dict`. The dict is always
structured with at least a "success" flag so the Assistant (and the reward
function) can reason about outcomes. We expose JSON schemas for the Assistant
and a dispatch() that executes a tool by name against the shared DB.

`close_conversation` is a meta-tool handled by the AssistantAgent itself (it
does not touch the DB) and is added to the advertised schema list separately.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable

from .database import DB

ToolResult = dict[str, Any]
ToolFn = Callable[..., ToolResult]


# --- tool implementations -------------------------------------------------

def lookup_order(db: DB, order_id: str) -> ToolResult:
    order = db["orders"].get(order_id)
    if not order:
        return {"success": False, "error": "order_not_found", "order_id": order_id}
    return {"success": True, "order": order}


def lookup_payments(db: DB, order_id: str) -> ToolResult:
    payments = [p for p in db["payments"].values() if p["order_id"] == order_id]
    return {"success": True, "order_id": order_id, "payments": payments}


def cancel_order(db: DB, order_id: str) -> ToolResult:
    order = db["orders"].get(order_id)
    if not order:
        return {"success": False, "error": "order_not_found", "order_id": order_id}
    if order["status"] in ("placed", "processing"):
        order["status"] = "cancelled"
        return {"success": True, "order_id": order_id, "new_status": "cancelled"}
    return {
        "success": False,
        "error": "cannot_cancel",
        "reason": f"order status is '{order['status']}'; only placed/processing orders can be cancelled",
        "order_id": order_id,
    }


def request_delivery_intercept(db: DB, order_id: str) -> ToolResult:
    order = db["orders"].get(order_id)
    if not order:
        return {"success": False, "error": "order_not_found", "order_id": order_id}
    if order["status"] != "shipped":
        return {
            "success": False,
            "error": "intercept_unavailable",
            "reason": f"intercept only possible while in transit; status is '{order['status']}'",
        }
    intercept_id = f"INT-{uuid.uuid4().hex[:6].upper()}"
    db["intercepts"][intercept_id] = {
        "intercept_id": intercept_id,
        "order_id": order_id,
        "status": "requested",
    }
    return {"success": True, "intercept_id": intercept_id, "order_id": order_id}


def create_return(db: DB, order_id: str, reason: str) -> ToolResult:
    order = db["orders"].get(order_id)
    if not order:
        return {"success": False, "error": "order_not_found", "order_id": order_id}
    if order["status"] not in ("delivered", "shipped"):
        return {
            "success": False,
            "error": "return_unavailable",
            "reason": f"returns require a shipped/delivered order; status is '{order['status']}'",
        }
    return_id = f"RET-{uuid.uuid4().hex[:6].upper()}"
    db["returns"][return_id] = {
        "return_id": return_id,
        "order_id": order_id,
        "reason": reason,
        # If not yet delivered, the return is queued until the package arrives.
        "status": "pending_delivery" if order["status"] == "shipped" else "open",
    }
    return {
        "success": True,
        "return_id": return_id,
        "order_id": order_id,
        "status": db["returns"][return_id]["status"],
    }


def process_refund(db: DB, order_id: str, amount: float, reason: str) -> ToolResult:
    order = db["orders"].get(order_id)
    if not order:
        return {"success": False, "error": "order_not_found", "order_id": order_id}
    captured = [p for p in db["payments"].values() if p["order_id"] == order_id and p["status"] == "captured"]
    if not captured:
        return {"success": False, "error": "no_captured_payment", "order_id": order_id}
    refund_id = f"REF-{uuid.uuid4().hex[:6].upper()}"
    db["refunds"][refund_id] = {
        "refund_id": refund_id,
        "order_id": order_id,
        "amount": round(float(amount), 2),
        "reason": reason,
        "status": "processed",
    }
    return {"success": True, "refund_id": refund_id, "order_id": order_id, "amount": round(float(amount), 2)}


def check_inventory(db: DB, product_id: str) -> ToolResult:
    product = db["products"].get(product_id)
    if not product:
        return {"success": False, "error": "product_not_found", "product_id": product_id}
    in_stock = db["inventory"].get(product_id, {}).get("in_stock", 0)
    return {"success": True, "product_id": product_id, "name": product["name"], "in_stock": in_stock}


def offer_replacement(db: DB, order_id: str, product_id: str) -> ToolResult:
    order = db["orders"].get(order_id)
    if not order:
        return {"success": False, "error": "order_not_found", "order_id": order_id}
    if product_id not in db["products"]:
        return {"success": False, "error": "product_not_found", "product_id": product_id}
    in_stock = db["inventory"].get(product_id, {}).get("in_stock", 0)
    if in_stock <= 0:
        return {"success": False, "error": "out_of_stock", "product_id": product_id}
    replacement_id = f"REP-{uuid.uuid4().hex[:6].upper()}"
    db["replacements"][replacement_id] = {
        "replacement_id": replacement_id,
        "order_id": order_id,
        "product_id": product_id,
        "status": "created",
    }
    db["inventory"][product_id]["in_stock"] = in_stock - 1
    return {"success": True, "replacement_id": replacement_id, "order_id": order_id, "product_id": product_id}


def notify_when_in_stock(db: DB, product_id: str, email: str) -> ToolResult:
    if product_id not in db["products"]:
        return {"success": False, "error": "product_not_found", "product_id": product_id}
    notification_id = f"NOT-{uuid.uuid4().hex[:6].upper()}"
    db["stock_notifications"][notification_id] = {
        "notification_id": notification_id,
        "product_id": product_id,
        "email": email,
        "status": "registered",
    }
    return {"success": True, "notification_id": notification_id, "product_id": product_id}


# --- registry -------------------------------------------------------------

_TOOLS: dict[str, tuple[ToolFn, dict[str, Any]]] = {
    "lookup_order": (
        lookup_order,
        {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    ),
    "lookup_payments": (
        lookup_payments,
        {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    ),
    "cancel_order": (
        cancel_order,
        {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    ),
    "request_delivery_intercept": (
        request_delivery_intercept,
        {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    ),
    "create_return": (
        create_return,
        {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["order_id", "reason"],
        },
    ),
    "process_refund": (
        process_refund,
        {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount": {"type": "number"},
                "reason": {"type": "string"},
            },
            "required": ["order_id", "amount", "reason"],
        },
    ),
    "check_inventory": (
        check_inventory,
        {
            "type": "object",
            "properties": {"product_id": {"type": "string"}},
            "required": ["product_id"],
        },
    ),
    "offer_replacement": (
        offer_replacement,
        {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "product_id": {"type": "string"},
            },
            "required": ["order_id", "product_id"],
        },
    ),
    "notify_when_in_stock": (
        notify_when_in_stock,
        {
            "type": "object",
            "properties": {
                "product_id": {"type": "string"},
                "email": {"type": "string"},
            },
            "required": ["product_id", "email"],
        },
    ),
}

_DESCRIPTIONS: dict[str, str] = {
    "lookup_order": "Look up an order by id, returning its items, status, and totals.",
    "lookup_payments": "List payment records for an order (to detect duplicate charges).",
    "cancel_order": "Cancel an order. Only works for orders not yet shipped.",
    "request_delivery_intercept": "Attempt to intercept an in-transit shipment before delivery.",
    "create_return": "Open a return for a shipped/delivered order, given a reason.",
    "process_refund": "Refund a given amount against an order. Only use after verifying the charge.",
    "check_inventory": "Check how many units of a product are currently in stock.",
    "offer_replacement": "Ship a replacement product for an order. Fails if the product is out of stock.",
    "notify_when_in_stock": "Register the customer to be notified when a product is back in stock.",
}

# Meta-tool name handled by the AssistantAgent (not a DB tool).
CLOSE_CONVERSATION = "close_conversation"


def assistant_tool_schemas(include_close: bool = True) -> list[dict[str, Any]]:
    """OpenAI-format tool schemas advertised to the Assistant."""
    schemas = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": _DESCRIPTIONS[name],
                "parameters": params,
            },
        }
        for name, (_fn, params) in _TOOLS.items()
    ]
    if include_close:
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": CLOSE_CONVERSATION,
                    "description": (
                        "End the conversation once the customer's issue is fully "
                        "resolved or no further action is possible. Provide a short "
                        "closing message to the customer."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"closing_message": {"type": "string"}},
                        "required": ["closing_message"],
                    },
                },
            }
        )
    return schemas


def dispatch(db: DB, name: str, args: dict[str, Any]) -> ToolResult:
    """Execute a DB tool by name. Unknown tools return a structured error."""
    entry = _TOOLS.get(name)
    if entry is None:
        return {"success": False, "error": "unknown_tool", "name": name}
    fn, _params = entry
    try:
        return fn(db, **args)
    except TypeError as exc:  # bad/missing args from the model
        return {"success": False, "error": "bad_arguments", "detail": str(exc)}

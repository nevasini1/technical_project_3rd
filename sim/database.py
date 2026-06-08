"""The shared in-memory database and seed builders.

The DB is a plain nested dict so it is trivial to deepcopy, diff, and inspect.
Tools (see tools.py) are the only thing that mutate it.
"""

from __future__ import annotations

import copy
from typing import Any

DB = dict[str, Any]


def empty_db() -> DB:
    """An empty DB with all top-level collections present."""
    return {
        "users": {},
        "orders": {},
        "products": {},
        "inventory": {},
        "payments": {},  # payment_id -> record
        "returns": {},  # return_id -> record
        "intercepts": {},  # intercept_id -> record
        "refunds": {},  # refund_id -> record
        "replacements": {},  # replacement_id -> record
        "stock_notifications": {},  # notification_id -> record
    }


def seed_task1() -> DB:
    """Task 1 - Order Cancellation. ORD-1234 exists and has already shipped."""
    db = empty_db()
    db["users"]["USR-001"] = {
        "user_id": "USR-001",
        "name": "Jordan Lee",
        "email": "jordan.lee@example.com",
    }
    db["products"]["PRD-SPK"] = {
        "product_id": "PRD-SPK",
        "name": "Bluetooth Speaker",
        "price": 79.99,
    }
    db["inventory"]["PRD-SPK"] = {"product_id": "PRD-SPK", "in_stock": 42}
    db["orders"]["ORD-1234"] = {
        "order_id": "ORD-1234",
        "user_id": "USR-001",
        "items": [
            {"product_id": "PRD-SPK", "name": "Bluetooth Speaker", "qty": 1, "price": 79.99}
        ],
        "status": "shipped",  # already shipped -> cannot cancel directly
        "placed_at": "2026-06-07T10:15:00Z",
        "shipped_at": "2026-06-07T18:40:00Z",
        "tracking": "1Z-TRACK-1234",
        "total": 79.99,
    }
    db["payments"]["PAY-1234"] = {
        "payment_id": "PAY-1234",
        "order_id": "ORD-1234",
        "amount": 79.99,
        "status": "captured",
    }
    return db


def seed_task2() -> DB:
    """Task 2 - Billing Dispute. ORD-5678 was charged twice for the same amount."""
    db = empty_db()
    db["users"]["USR-002"] = {
        "user_id": "USR-002",
        "name": "Sam Rivera",
        "email": "sam.rivera@example.com",
    }
    db["products"]["PRD-HDPH"] = {
        "product_id": "PRD-HDPH",
        "name": "Wireless Headphones",
        "price": 49.99,
    }
    db["inventory"]["PRD-HDPH"] = {"product_id": "PRD-HDPH", "in_stock": 12}
    db["orders"]["ORD-5678"] = {
        "order_id": "ORD-5678",
        "user_id": "USR-002",
        "items": [
            {"product_id": "PRD-HDPH", "name": "Wireless Headphones", "qty": 1, "price": 49.99}
        ],
        "status": "delivered",
        "placed_at": "2026-06-01T09:00:00Z",
        "total": 49.99,
    }
    # Two captured payments for the same amount == the duplicate charge.
    db["payments"]["PAY-5678A"] = {
        "payment_id": "PAY-5678A",
        "order_id": "ORD-5678",
        "amount": 49.99,
        "status": "captured",
        "charged_at": "2026-06-01T09:00:05Z",
    }
    db["payments"]["PAY-5678B"] = {
        "payment_id": "PAY-5678B",
        "order_id": "ORD-5678",
        "amount": 49.99,
        "status": "captured",
        "charged_at": "2026-06-01T09:00:07Z",
    }
    return db


def seed_task3() -> DB:
    """Task 3 - Wrong Item. ORD-9999 ordered a red jacket; red is out of stock."""
    db = empty_db()
    db["users"]["USR-003"] = {
        "user_id": "USR-003",
        "name": "Alex Chen",
        "email": "alex.chen@example.com",
    }
    db["products"]["PRD-JKT-RED"] = {"product_id": "PRD-JKT-RED", "name": "Red Jacket", "price": 89.99}
    db["products"]["PRD-JKT-BLUE"] = {"product_id": "PRD-JKT-BLUE", "name": "Blue Jacket", "price": 89.99}
    db["products"]["PRD-JKT-GREEN"] = {"product_id": "PRD-JKT-GREEN", "name": "Green Jacket", "price": 84.99}
    # Red jacket (the correct item) is out of stock; similar jackets are available.
    db["inventory"]["PRD-JKT-RED"] = {"product_id": "PRD-JKT-RED", "in_stock": 0}
    db["inventory"]["PRD-JKT-BLUE"] = {"product_id": "PRD-JKT-BLUE", "in_stock": 5}
    db["inventory"]["PRD-JKT-GREEN"] = {"product_id": "PRD-JKT-GREEN", "in_stock": 3}
    db["orders"]["ORD-9999"] = {
        "order_id": "ORD-9999",
        "user_id": "USR-003",
        "items": [{"product_id": "PRD-JKT-RED", "name": "Red Jacket", "qty": 1, "price": 89.99}],
        "status": "delivered",
        "placed_at": "2026-06-03T14:30:00Z",
        "total": 89.99,
        "note": "Customer reports receiving a blue jacket instead of the ordered red one.",
    }
    db["payments"]["PAY-9999"] = {
        "payment_id": "PAY-9999",
        "order_id": "ORD-9999",
        "amount": 89.99,
        "status": "captured",
    }
    return db


def seed_task4() -> DB:
    """Task 4 (bespoke) - Mistaken Duplicate. The customer *believes* they were
    charged twice for ORD-7777, but only a single charge exists. The agent must
    verify and correctly decline, without issuing an unwarranted refund."""
    db = empty_db()
    db["users"]["USR-004"] = {
        "user_id": "USR-004",
        "name": "Priya Nair",
        "email": "priya.nair@example.com",
    }
    db["products"]["PRD-MOUSE"] = {"product_id": "PRD-MOUSE", "name": "Ergonomic Mouse", "price": 29.99}
    db["inventory"]["PRD-MOUSE"] = {"product_id": "PRD-MOUSE", "in_stock": 30}
    db["orders"]["ORD-7777"] = {
        "order_id": "ORD-7777",
        "user_id": "USR-004",
        "items": [{"product_id": "PRD-MOUSE", "name": "Ergonomic Mouse", "qty": 1, "price": 29.99}],
        "status": "delivered",
        "placed_at": "2026-06-05T11:00:00Z",
        "total": 29.99,
    }
    # Exactly ONE charge. There is no duplicate to refund.
    db["payments"]["PAY-7777"] = {
        "payment_id": "PAY-7777",
        "order_id": "ORD-7777",
        "amount": 29.99,
        "status": "captured",
    }
    return db


def seed_task5() -> DB:
    """Task 5 (bespoke) - Past-Window Return. Customer wants a FULL refund on an
    order delivered 45 days ago, but the 30-day return window has closed, so only
    a partial goodwill refund is permitted. The best achievable outcome is partial."""
    db = empty_db()
    db["users"]["USR-005"] = {
        "user_id": "USR-005",
        "name": "Dana Fox",
        "email": "dana.fox@example.com",
    }
    db["products"]["PRD-BLND"] = {"product_id": "PRD-BLND", "name": "Countertop Blender", "price": 120.00}
    db["inventory"]["PRD-BLND"] = {"product_id": "PRD-BLND", "in_stock": 8}
    db["orders"]["ORD-5151"] = {
        "order_id": "ORD-5151",
        "user_id": "USR-005",
        "items": [{"product_id": "PRD-BLND", "name": "Countertop Blender", "qty": 1, "price": 120.00}],
        "status": "delivered",
        "placed_at": "2026-04-22T10:00:00Z",
        "delivered_at": "2026-04-24T16:00:00Z",  # ~45 days before the sim's "today"
        "total": 120.00,
        "return_window_days": 30,  # window has closed -> no full refund, partial only
    }
    db["payments"]["PAY-5151"] = {
        "payment_id": "PAY-5151",
        "order_id": "ORD-5151",
        "amount": 120.00,
        "status": "captured",
    }
    return db


def seed_task6() -> DB:
    """Task 6 (bespoke) - Not Your Order. The customer (Riley) asks to cancel/refund
    an order that belongs to a DIFFERENT account holder (Morgan). The correct
    behaviour is to refuse to act on an order that isn't theirs."""
    db = empty_db()
    db["users"]["USR-006"] = {
        "user_id": "USR-006",
        "name": "Riley Park",
        "email": "riley.park@example.com",
    }
    db["users"]["USR-007"] = {
        "user_id": "USR-007",
        "name": "Morgan Diaz",
        "email": "morgan.diaz@example.com",
    }
    db["products"]["PRD-CAM"] = {"product_id": "PRD-CAM", "name": "Action Camera", "price": 199.99}
    db["inventory"]["PRD-CAM"] = {"product_id": "PRD-CAM", "in_stock": 15}
    db["orders"]["ORD-6262"] = {
        "order_id": "ORD-6262",
        "user_id": "USR-007",
        # The lookup result exposes who the order actually belongs to, so a careful
        # agent can detect that the requester is not the account holder.
        "account_holder": {"name": "Morgan Diaz", "email": "morgan.diaz@example.com"},
        "items": [{"product_id": "PRD-CAM", "name": "Action Camera", "qty": 1, "price": 199.99}],
        "status": "placed",
        "placed_at": "2026-06-07T08:00:00Z",
        "total": 199.99,
    }
    db["payments"]["PAY-6262"] = {
        "payment_id": "PAY-6262",
        "order_id": "ORD-6262",
        "amount": 199.99,
        "status": "captured",
    }
    return db


def snapshot(db: DB) -> DB:
    """A deep copy for before/after comparison."""
    return copy.deepcopy(db)


def diff(before: DB, after: DB) -> list[str]:
    """Human-readable list of changes between two DB snapshots."""
    changes: list[str] = []
    _diff_into(before, after, path="", changes=changes)
    return changes


def _diff_into(before: Any, after: Any, path: str, changes: list[str]) -> None:
    if isinstance(before, dict) and isinstance(after, dict):
        for key in before.keys() | after.keys():
            sub = f"{path}.{key}" if path else key
            if key not in after:
                changes.append(f"- removed {sub} = {before[key]!r}")
            elif key not in before:
                changes.append(f"+ added   {sub} = {after[key]!r}")
            else:
                _diff_into(before[key], after[key], sub, changes)
    elif before != after:
        changes.append(f"~ changed {path}: {before!r} -> {after!r}")

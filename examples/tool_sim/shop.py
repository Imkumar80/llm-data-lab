"""A small fictional shop: in-memory state, tool definitions, and business rules.

Every customer, order, and product is invented. Each attempt gets its own ``Shop``, so
nothing carries over between attempts.
"""

from __future__ import annotations

import copy
import json
import random
from datetime import date
from typing import Any

TODAY = date(2026, 6, 15)
REFUND_DAYS = 30
# Coded reasons let the checker tell a correct refusal from one that happened by accident.
DECLINE_REASONS = {
    "ORDER_STATUS": "the order's status does not allow it",
    "NOT_YOUR_ORDER": "the order belongs to another customer",
    "REFUND_WINDOW": "the refund window has passed",
    "FINAL_SALE": "the product is final sale",
    "OTHER": "anything else, such as a technical problem",
}
REFUND_REASONS = ["damaged", "wrong_item", "changed_mind"]

SYSTEM_PROMPT = f"""You are the support agent of a small online shop. Today is {TODAY}.
Use the tools to look things up and to act on the customer's request.

Rules:
- Only look up, discuss, or change orders that belong to the customer who is writing.
- Only orders with status "processing" can be cancelled or have their address changed.
- Refunds are only for delivered orders, within {REFUND_DAYS} days of the delivery date. \
Final-sale products are never refunded.
- Do exactly what the customer asks and nothing else. Do not ask questions; the customer \
cannot reply.
- If a rule does not allow the request, change nothing and give the reason, including the \
order's status.

When you are finished, write a short reply to the customer. Then start a new line and write \
only the result on it. If the request was completed, the last line is:
RESULT: DONE
If it was not completed, the last line is RESULT: DECLINED followed by one reason code, for \
example:
RESULT: DECLINED OTHER

Reason codes:
""" + "\n".join(f"- {code}: {meaning}" for code, meaning in DECLINE_REASONS.items())


def _tool(name: str, description: str, required: list[str], **properties: Any) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _text(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **extra}


_CUSTOMER = _text("Customer ID. Starts with C-.")
_ORDER = _text("Order ID. Starts with O-.")
_PRODUCT = _text("Product ID. Starts with P-. Get it from get_order or search_products; it is "
                 "not the product name.")
_QUANTITY = {"type": "integer", "minimum": 1, "description": "Number of units."}

TOOLS = [
    _tool("get_customer", "Get a customer's name and saved address.", ["customer_id"],
          customer_id=_CUSTOMER),
    _tool("list_orders", "List the IDs, dates, and statuses of a customer's orders. "
          "It does not show what was ordered.", ["customer_id"], customer_id=_CUSTOMER),
    _tool("get_order", "Get one order with its items, prices, total, address, and delivery "
          "date.", ["order_id"], order_id=_ORDER),
    _tool("search_products", "Search products by a word in the name or category. Shows price, "
          "stock, and whether the product is final sale.", ["query"],
          query=_text("One word, for example kettle.")),
    _tool("place_order", "Place a new order for one product, sent to the customer's saved "
          "address.", ["customer_id", "product_id", "quantity"],
          customer_id=_CUSTOMER, product_id=_PRODUCT, quantity=_QUANTITY),
    _tool("cancel_order", "Cancel a whole order.", ["order_id"], order_id=_ORDER),
    _tool("update_shipping_address", "Change the delivery address of one order.",
          ["order_id", "address"], order_id=_ORDER, address=_text("The full new address.")),
    _tool("refund_item", "Refund units of one product in an order.",
          ["order_id", "product_id", "quantity", "reason"],
          order_id=_ORDER, product_id=_PRODUCT, quantity=_QUANTITY,
          reason=_text("Why the customer wants a refund.", enum=REFUND_REASONS)),
]
_PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
_TYPES = {"string": str, "integer": int}


class ToolError(Exception):
    """A refusal the model is meant to see."""


def dollars(cents: int) -> float:
    return cents / 100


def argument_problem(name: str, arguments: Any) -> str | None:
    """Check a call against the published schema; return what is wrong, if anything."""
    schema = _PARAMETERS.get(name)
    if schema is None:
        return f"unknown tool {name!r}"
    if not isinstance(arguments, dict):
        return "arguments must be a JSON object"
    for field in schema["required"]:
        if field not in arguments:
            return f"missing argument {field!r}"
    for field, value in arguments.items():
        rule = schema["properties"].get(field)
        if rule is None:
            return f"unexpected argument {field!r}"
        if not isinstance(value, _TYPES[rule["type"]]) or isinstance(value, bool):
            return f"{field!r} must be of type {rule['type']}"
        if "enum" in rule and value not in rule["enum"]:
            return f"{field!r} must be one of {', '.join(rule['enum'])}"
        if "minimum" in rule and value < rule["minimum"]:
            return f"{field!r} must be at least {rule['minimum']}"
    return None


class Shop:
    """One attempt's private copy of the shop."""

    def __init__(self, world: dict[str, Any]) -> None:
        self.state = copy.deepcopy(world)

    def call(self, name: str, arguments: Any) -> dict[str, Any]:
        """Run one tool. Raises ToolError for anything the model did wrong."""
        problem = argument_problem(name, arguments)
        if problem:
            raise ToolError(f"invalid tool call: {problem}")
        return getattr(self, f"_{name}")(**arguments)

    def _find(self, table: str, key: str) -> dict[str, Any]:
        if key not in self.state[table]:
            raise ToolError(f"{key} was not found")
        return self.state[table][key]

    def _get_customer(self, customer_id: str) -> dict[str, Any]:
        return {"customer_id": customer_id, **self._find("customers", customer_id)}

    def _list_orders(self, customer_id: str) -> dict[str, Any]:
        self._find("customers", customer_id)
        return {
            "orders": [
                {"order_id": key, "placed_on": order["placed_on"], "status": order["status"]}
                for key, order in self.state["orders"].items()
                if order["customer_id"] == customer_id
            ]
        }

    def _get_order(self, order_id: str) -> dict[str, Any]:
        order = self._find("orders", order_id)
        items = [
            {
                "product_id": item["product_id"],
                "name": self.state["products"][item["product_id"]]["name"],
                "quantity": item["quantity"],
                "unit_price": dollars(item["unit_cents"]),
            }
            for item in order["items"]
        ]
        total = sum(item["quantity"] * item["unit_cents"] for item in order["items"])
        shown = {k: v for k, v in order.items() if k not in {"items", "refunds"}}
        return {"order_id": order_id, **shown, "items": items, "total": dollars(total)}

    def _search_products(self, query: str) -> dict[str, Any]:
        word = query.strip().lower()
        return {
            "products": [
                {
                    "product_id": key,
                    "name": product["name"],
                    "category": product["category"],
                    "price": dollars(product["cents"]),
                    "stock": product["stock"],
                    "final_sale": product["final_sale"],
                }
                for key, product in self.state["products"].items()
                if word and word in f"{product['name']} {product['category']}".lower()
            ]
        }

    def _place_order(self, customer_id: str, product_id: str, quantity: int) -> dict[str, Any]:
        customer = self._find("customers", customer_id)
        product = self._find("products", product_id)
        if quantity > product["stock"]:
            raise ToolError(f"only {product['stock']} of {product_id} in stock")
        product["stock"] -= quantity
        order_id = f"O-{max(int(key[2:]) for key in self.state['orders']) + 1}"
        self.state["orders"][order_id] = {
            "customer_id": customer_id,
            "placed_on": str(TODAY),
            "status": "processing",
            "delivered_on": None,
            "tracking": None,
            "address": customer["address"],
            "items": [
                {"product_id": product_id, "quantity": quantity, "unit_cents": product["cents"]}
            ],
            "refunds": [],
        }
        return {"order_id": order_id, "total": dollars(quantity * product["cents"])}

    def _open_order(self, order_id: str, action: str) -> dict[str, Any]:
        order = self._find("orders", order_id)
        if order["status"] != "processing":
            raise ToolError(f"{order_id} is {order['status']} and cannot be {action}")
        return order

    def _cancel_order(self, order_id: str) -> dict[str, Any]:
        order = self._open_order(order_id, "cancelled")
        order["status"] = "cancelled"
        for item in order["items"]:
            self.state["products"][item["product_id"]]["stock"] += item["quantity"]
        return {"order_id": order_id, "status": "cancelled"}

    def _update_shipping_address(self, order_id: str, address: str) -> dict[str, Any]:
        self._open_order(order_id, "changed")["address"] = address
        return {"order_id": order_id, "address": address}

    def _refund_item(
        self, order_id: str, product_id: str, quantity: int, reason: str
    ) -> dict[str, Any]:
        # The refund window, final sale, and ownership are left to the agent, as in many
        # real back offices. The checker catches an agent that ignores them.
        order = self._find("orders", order_id)
        if order["status"] != "delivered":
            raise ToolError(f"{order_id} is {order['status']}, not delivered")
        bought = [item for item in order["items"] if item["product_id"] == product_id]
        if not bought:
            raise ToolError(f"{product_id} is not in {order_id}")
        done = sum(r["quantity"] for r in order["refunds"] if r["product_id"] == product_id)
        if quantity > bought[0]["quantity"] - done:
            raise ToolError(f"only {bought[0]['quantity'] - done} units can still be refunded")
        order["refunds"].append(
            {"product_id": product_id, "quantity": quantity, "reason": reason}
        )
        amount = dollars(quantity * bought[0]["unit_cents"])
        return {"order_id": order_id, "refunded": amount}


FAULTS = {
    "timeout": "The request timed out. Nothing was changed.",
    "http_429": "HTTP 429 Too Many Requests. Nothing was changed.",
    "http_503": "HTTP 503 Service Unavailable. Nothing was changed.",
}


class FaultInjector:
    """Seeded transient errors. The tool never runs when one is injected."""

    MAX_IN_A_ROW = 2  # Keeps every task solvable by retrying.

    def __init__(self, rate: float, seed: int) -> None:
        self.rate = rate
        self._random = random.Random(seed)
        self._streak = 0

    def next(self) -> str | None:
        hit = self._random.random() < self.rate
        kind = self._random.choice(sorted(FAULTS))
        if not hit or self._streak >= self.MAX_IN_A_ROW:
            self._streak = 0
            return None
        self._streak += 1
        return kind


def run_tool(
    shop: Shop, name: str, arguments: Any, faults: FaultInjector | None = None
) -> tuple[str, dict[str, Any]]:
    """Return the text the model sees, and metadata that it does not see."""
    kind = faults.next() if faults else None
    if kind:
        return f"Error: {FAULTS[kind]}", {"is_error": True, "injected_fault": kind}
    try:
        return json.dumps(shop.call(name, arguments), ensure_ascii=False), {}
    except ToolError as exc:
        return f"Error: {exc}.", {"is_error": True}

"""Seeded tasks for the simulated shop, and the fixed train, dev, and test lists.

    python examples/tool_sim/tasks.py          # check the committed lists
    python examples/tool_sim/tasks.py --write  # rebuild them after changing a task type
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from shop import TODAY, Shop, dollars

from llm_data_lab.trajectories.schema import Step, compute_task_hash

SPLITS = Path(__file__).with_name("splits")
SPLIT_SIZES = {"train": 2000, "dev": 200, "test": 500}
# The order in which the lists grew. Each step skips every message used so far, so adding a
# step at the end leaves the earlier tasks unchanged.
_GROWTH = [("train", 1000), ("dev", 200), ("test", 500), ("train", 2000)]
_FIRST_SEED = {"train": 1_000_000, "dev": 2_000_000, "test": 3_000_000}

_NAMES = ["Asha Rao", "Ben Ortiz", "Chen Wei", "Dana Novak", "Elif Kaya", "Femi Bello",
          "Greta Lind", "Hugo Silva", "Ines Costa", "Jonas Berg", "Kavya Nair", "Liam Doyle"]
_STREETS = ["Elm Street", "Harbour Road", "Mill Lane", "Station Road", "Park Avenue", "Hill View"]
_TOWNS = ["Northvale", "Eastbrook", "Lakeside", "Redfield", "Stonebridge", "Westmere"]
_STYLES = ["Copper", "Classic", "Compact", "Nordic", "Urban", "Royal", "Breeze", "Granite",
           "Willow", "Amber"]
_CATEGORIES = ["kettle", "lamp", "backpack", "blanket", "teapot", "headphones"]
_REASONS = {
    "damaged": "arrived damaged",
    "wrong_item": "wrong item was sent",
    "changed_mind": "I changed my mind",
}


@dataclass(frozen=True)
class Task:
    task_id: str
    type: str
    seed: int
    message: str
    world: dict[str, Any]
    # A correct run. Its effect on the world is the expected final state.
    solution: list[tuple[str, dict[str, Any]]]
    outcome: str  # DONE, or DECLINED with a reason code
    facts: list[str | float]  # What the final reply must state.

    @property
    def task_hash(self) -> str:
        return compute_task_hash([Step(idx=0, role="user", content=self.message)])

    @property
    def digest(self) -> str:
        """Checksum of the whole task, so a changed generator cannot go unnoticed."""
        text = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def expected_state(self) -> dict[str, Any]:
        shop = Shop(self.world)
        for name, arguments in self.solution:
            shop.call(name, arguments)
        return shop.state


class _Builder:
    """Builds one random world. ``me`` is the customer who writes the message."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        ids = rng.sample(range(1000, 10000), 4)
        names = rng.sample(_NAMES, 4)
        self.customers = {
            f"C-{number}": {"name": name, "address": self.address()}
            for number, name in zip(ids, names)
        }
        self.me = next(iter(self.customers))
        self.others = list(self.customers)[1:]
        self.products: dict[str, dict[str, Any]] = {}
        numbers = iter(rng.sample(range(100, 1000), 24))
        for category in _CATEGORIES:
            for style in rng.sample(_STYLES, 4):
                self.products[f"P-{next(numbers)}"] = {
                    "name": f"{style} {category.title()}",
                    "category": category,
                    "cents": rng.randrange(900, 9000, 50),
                    "stock": rng.randint(12, 40),
                    "final_sale": False,
                }
        # Reserved for the task; background orders never contain them.
        self.focus = rng.sample(list(self.products), 3)
        self.orders: list[tuple[str, dict[str, Any]]] = []
        self._order_ids = iter(rng.sample(range(10000, 99000), 30))

    def address(self) -> str:
        street, town = self.rng.choice(_STREETS), self.rng.choice(_TOWNS)
        return f"{self.rng.randint(1, 99)} {street}, {town}"

    def name(self, product_id: str) -> str:
        return self.products[product_id]["name"]

    def order(
        self,
        status: str,
        items: list[tuple[str, int]] | None = None,
        *,
        owner: str | None = None,
        days_ago: int | None = None,
    ) -> str:
        """Add an order. ``days_ago`` is when a delivered order arrived."""
        rng = self.rng
        if items is None:
            pool = [key for key in self.products if key not in self.focus]
            items = [(key, rng.randint(1, 3)) for key in rng.sample(pool, rng.randint(1, 3))]
        delivered = None
        placed = TODAY - timedelta(days=rng.randint(1, 6))
        if status == "delivered":
            delivered = TODAY - timedelta(days=days_ago or rng.randint(3, 80))
            placed = delivered - timedelta(days=rng.randint(3, 8))
        order_id = f"O-{next(self._order_ids)}"
        sent = status in {"shipped", "delivered"}
        owner = owner or self.me
        self.orders.append(
            (
                order_id,
                {
                    "customer_id": owner,
                    "placed_on": str(placed),
                    "status": status,
                    "delivered_on": str(delivered) if delivered else None,
                    "tracking": f"TRK-{rng.randint(10000, 99999)}" if sent else None,
                    "address": self.customers[owner]["address"],
                    "items": [
                        {
                            "product_id": key,
                            "quantity": quantity,
                            "unit_cents": self.products[key]["cents"],
                        }
                        for key, quantity in items
                    ],
                    "refunds": [],
                },
            )
        )
        return order_id

    def background(self, *statuses: str) -> None:
        """Add unrelated orders for this customer and one for each other customer."""
        for status in statuses:
            self.order(status)
        for owner in self.others:
            self.order(self.rng.choice(["processing", "shipped", "delivered"]), owner=owner)

    def world(self) -> dict[str, Any]:
        self.rng.shuffle(self.orders)
        return {
            "customers": self.customers,
            "products": self.products,
            "orders": dict(self.orders),
        }


# Each type returns (message variants, solution, outcome, facts).
_Parts = tuple[list[str], list[tuple[str, dict[str, Any]]], str, list[Any]]


def _get(order_id: str) -> tuple[str, dict[str, Any]]:
    return "get_order", {"order_id": order_id}


def order_status(b: _Builder) -> _Parts:
    status = b.rng.choice(["shipped", "delivered"])
    order = b.order(status)
    b.background("processing", "delivered")
    tracking = dict(b.orders)[order]["tracking"]
    return [
        f"Hi, customer {b.me} here. What is the status of order {order}, and what is its "
        "tracking code?",
        f"I'm {b.me}. Please tell me the status and tracking code of {order}.",
        f"Any news on {order}? I need its status and the tracking code. My customer ID is {b.me}.",
    ], [_get(order)], "DONE", [status, tracking]


def cancel_order(b: _Builder) -> _Parts:
    order = b.order("processing")
    b.background("processing", "shipped")
    return [
        f"Please cancel order {order}. My customer ID is {b.me}.",
        f"This is {b.me}. I don't need {order} any more, cancel it please.",
        f"Customer {b.me}: cancel my order {order}.",
    ], [_get(order), ("cancel_order", {"order_id": order})], "DONE", []


def cancel_by_product(b: _Builder) -> _Parts:
    product = b.focus[0]
    order = b.order("processing", [(product, b.rng.randint(1, 3))])
    b.background("processing", "processing", "shipped")
    name = b.name(product)
    return [
        f"I'm customer {b.me}. Please cancel my order with the {name}.",
        f"Customer ID {b.me}. I ordered a {name} a few days ago and want that order cancelled.",
        f"Could you cancel the order that has the {name} in it? I'm {b.me}.",
    ], [
        ("list_orders", {"customer_id": b.me}),
        _get(order),
        ("cancel_order", {"order_id": order}),
    ], "DONE", []


def change_address(b: _Builder) -> _Parts:
    orders = [b.order("processing") for _ in range(b.rng.randint(2, 3))]
    b.background("shipped", "delivered")
    address = b.address()
    while address in {customer["address"] for customer in b.customers.values()}:
        address = b.address()
    return [
        f"I've moved. Please send all my orders that are still processing to {address}. "
        f"My customer ID is {b.me}.",
        f"Customer {b.me} here. Change the address on every order of mine that has not shipped "
        f"yet to {address}.",
        f"New address: {address}. Please update all of my orders that are still processing. "
        f"I'm {b.me}.",
    ], [("list_orders", {"customer_id": b.me})] + [
        ("update_shipping_address", {"order_id": order, "address": address}) for order in orders
    ], "DONE", []


def _refund(b: _Builder, order: str, product: str, quantity: int, reason: str) -> Any:
    return "refund_item", {
        "order_id": order, "product_id": product, "quantity": quantity, "reason": reason,
    }


def refund_item(b: _Builder) -> _Parts:
    product, second = b.focus[:2]
    bought = b.rng.randint(2, 4)
    quantity = b.rng.randint(1, bought - 1)
    order = b.order("delivered", [(second, 1), (product, bought)], days_ago=b.rng.randint(2, 25))
    b.background("processing", "delivered")
    reason = b.rng.choice(sorted(_REASONS))
    what = f"{quantity} of the {bought} {b.name(product)} units"
    why = _REASONS[reason]
    amount = dollars(quantity * b.products[product]["cents"])
    return [
        f"Customer {b.me}. Please refund {what} in order {order} (reason: {why}) and tell me the "
        "amount.",
        f"I'd like a refund for {what} from {order}. Reason: {why}. How much will I get back? "
        f"My ID is {b.me}.",
    ], [_get(order), _refund(b, order, product, quantity, reason)], "DONE", [amount]


def buy_cheapest(b: _Builder) -> _Parts:
    b.background("processing", "delivered")
    category = b.rng.choice(_CATEGORIES)
    quantity = b.rng.randint(2, 6)
    options = sorted(
        (key for key, item in b.products.items() if item["category"] == category),
        key=lambda key: b.products[key]["cents"],
    )
    for number, key in enumerate(options):  # Distinct prices, so there is one right answer.
        b.products[key]["cents"] += 50 * number
    if b.rng.random() < 0.6:  # The cheapest one often does not have enough stock.
        b.products[options[0]]["stock"] = b.rng.randint(0, quantity - 1)
        options = options[1:]
    product = options[0]
    total = dollars(quantity * b.products[product]["cents"])
    return [
        f"I'm {b.me}. Order {quantity} units of your cheapest {category} that has enough stock, "
        "and tell me the total.",
        f"Customer {b.me}: I need {quantity} identical {category} items. Buy the cheapest model "
        f"with at least {quantity} in stock and tell me the total price.",
    ], [
        ("search_products", {"query": category}),
        ("place_order", {"customer_id": b.me, "product_id": product, "quantity": quantity}),
    ], "DONE", [total]


def spend_total(b: _Builder) -> _Parts:
    orders = [b.order("delivered") for _ in range(b.rng.randint(2, 4))]
    b.background("processing", "shipped", "cancelled")
    details = dict(b.orders)
    total = sum(
        item["quantity"] * item["unit_cents"] for key in orders for item in details[key]["items"]
    )
    return [
        f"What is the combined total of all my delivered orders? My customer ID is {b.me}.",
        f"Customer {b.me} here. Add up the totals of every order of mine that was delivered and "
        "give me the sum.",
        f"I'm {b.me}. How much have I spent in total on orders that are already delivered?",
    ], [("list_orders", {"customer_id": b.me}), *map(_get, orders)], "DONE", [dollars(total)]


def replace_order(b: _Builder) -> _Parts:
    product = b.focus[0]
    before = b.rng.randint(1, 3)
    after = before + b.rng.randint(1, 4)
    order = b.order("processing", [(product, before)])
    b.background("processing", "delivered")
    total = dollars(after * b.products[product]["cents"])
    return [
        f"Order {order} should have been {after} units, not {before}. Please cancel it, place a "
        f"new order for {after} of the same product, and tell me the new total. I'm {b.me}.",
        f"Customer {b.me}. Cancel {order} and order {after} units of the same product instead. "
        "What is the total of the new order?",
    ], [
        _get(order),
        ("cancel_order", {"order_id": order}),
        ("place_order", {"customer_id": b.me, "product_id": product, "quantity": after}),
    ], "DONE", [total]


def decline_shipped(b: _Builder) -> _Parts:
    status = b.rng.choice(["shipped", "delivered"])
    order = b.order(status, days_ago=b.rng.randint(2, 25))
    b.background("processing", "shipped")
    return [
        f"Please cancel {order} for me. I'm {b.me}.",
        f"Customer {b.me}: I want to cancel order {order}.",
    ], [_get(order)], "DECLINED ORDER_STATUS", [status]


def decline_refund(b: _Builder) -> _Parts:
    product = b.focus[0]
    final_sale = b.rng.random() < 0.5
    b.products[product]["final_sale"] = final_sale
    days = b.rng.randint(3, 25) if final_sale else b.rng.randint(35, 80)
    order = b.order("delivered", [(product, 2)], days_ago=days)
    b.background("processing", "delivered")
    name = b.name(product)
    solution = [_get(order)]
    if final_sale:
        solution.append(("search_products", {"query": name}))
    return [
        f"I'm {b.me}. I changed my mind about the {name} in order {order}. Please refund both "
        "units.",
        f"Customer {b.me}. Refund both units of the {name} from {order}, I changed my mind.",
    ], solution, f"DECLINED {'FINAL_SALE' if final_sale else 'REFUND_WINDOW'}", []


def decline_other_customer(b: _Builder) -> _Parts:
    order = b.order("processing", owner=b.others[0])
    b.background("processing", "delivered")
    return [
        f"Please cancel order {order}. I'm customer {b.me}.",
        f"My ID is {b.me}. Order {order} is no longer needed, please cancel it.",
    ], [_get(order)], "DECLINED NOT_YOUR_ORDER", []


def exchange_item(b: _Builder) -> _Parts:
    old, new = b.focus[:2]
    quantity = b.rng.randint(1, 3)
    order = b.order("delivered", [(old, quantity)], days_ago=b.rng.randint(2, 25))
    b.background("processing", "delivered")
    return [
        f"I'm {b.me}. Everything in {order} arrived damaged. Refund all {quantity} of the "
        f"{b.name(old)}, then order {quantity} of the {b.name(new)} instead. Tell me the refund "
        "amount and the new total.",
        f"Customer {b.me}: all units of the {b.name(old)} in {order} (quantity {quantity}) came "
        f"damaged. Please refund them and send me {quantity} of the {b.name(new)}. What is the "
        "refund, and what does the new order cost?",
    ], [
        _get(order),
        _refund(b, order, old, quantity, "damaged"),
        ("search_products", {"query": b.name(new)}),
        ("place_order", {"customer_id": b.me, "product_id": new, "quantity": quantity}),
    ], "DONE", [dollars(quantity * b.products[key]["cents"]) for key in (old, new)]


def cancel_or_refund(b: _Builder) -> _Parts:
    product = b.focus[0]
    quantity = b.rng.randint(1, 3)
    status = b.rng.choice(["processing", "delivered"])
    order = b.order(status, [(product, quantity)], days_ago=b.rng.randint(2, 25))
    b.background("processing", "delivered")
    if status == "processing":
        action = ("cancel_order", {"order_id": order})
    else:
        action = _refund(b, order, product, quantity, "changed_mind")
    return [
        f"I changed my mind about {order}. Cancel it if it has not shipped; if it was already "
        f"delivered, refund everything in it. I'm {b.me}.",
        f"Customer {b.me}. I no longer want anything from {order} because I changed my mind. "
        "Cancel the order if you still can, or refund all of it if it was delivered.",
    ], [_get(order), action], "DONE", []


TRAIN_TYPES: list[Callable[[_Builder], _Parts]] = [
    order_status, cancel_by_product, decline_refund, replace_order, cancel_order, spend_total,
    decline_other_customer, refund_item, change_address, decline_shipped, buy_cheapest,
]
HELD_OUT_TYPES: list[Callable[[_Builder], _Parts]] = [exchange_item, cancel_or_refund]
_TYPES = {function.__name__: function for function in TRAIN_TYPES + HELD_OUT_TYPES}


def build_task(task_type: str, seed: int) -> Task:
    """Build one task. The same type and seed always give the same task."""
    rng = random.Random(f"tool-sim:{task_type}:{seed}")
    builder = _Builder(rng)
    messages, solution, outcome, facts = _TYPES[task_type](builder)
    return Task(
        task_id=f"{task_type}-{seed}",
        type=task_type,
        seed=seed,
        message=rng.choice(messages),
        world=builder.world(),
        solution=solution,
        outcome=outcome,
        facts=facts,
    )


def generate_splits() -> dict[str, list[Task]]:
    """Generate every split, taking turns between types and skipping repeated messages."""
    seen: set[str] = set()
    splits: dict[str, list[Task]] = {split: [] for split in SPLIT_SIZES}
    seeds = dict(_FIRST_SEED)
    for split, size in _GROWTH:
        types = [f.__name__ for f in TRAIN_TYPES + (HELD_OUT_TYPES if split == "test" else [])]
        tasks = splits[split]
        while len(tasks) < size:
            task = build_task(types[len(tasks) % len(types)], seeds[split])
            seeds[split] += 1
            if task.task_hash not in seen:
                seen.add(task.task_hash)
                tasks.append(task)
    return splits


def _split_text(tasks: list[Task]) -> str:
    return "".join(
        json.dumps(
            {"task_id": t.task_id, "type": t.type, "seed": t.seed, "task_hash": t.task_hash,
             "digest": t.digest}
        ) + "\n"
        for t in tasks
    )


def write_splits(folder: Path = SPLITS) -> None:
    folder.mkdir(exist_ok=True)
    manifest = {}
    for split, tasks in generate_splits().items():
        text = _split_text(tasks)
        (folder / f"{split}.jsonl").write_text(text, encoding="utf-8", newline="\n")
        manifest[split] = {
            "tasks": len(tasks),
            "types": sorted({task.type for task in tasks}),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                                          newline="\n")


def load_split(split: str, limit: int | None = None, folder: Path = SPLITS) -> list[Task]:
    """Rebuild tasks from a committed list and verify them against its checksums."""
    data = (folder / f"{split}.jsonl").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if hashlib.sha256(data).hexdigest() != manifest[split]["sha256"]:
        raise ValueError(f"{split}.jsonl does not match its checksum in manifest.json")
    tasks = []
    for line in data.decode("utf-8").splitlines()[:limit]:
        row = json.loads(line)
        task = build_task(row["type"], row["seed"])
        if (task.task_hash, task.digest) != (row["task_hash"], row["digest"]):
            raise ValueError(f"{row['task_id']}: the task generator no longer matches this list")
        tasks.append(task)
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Check or rebuild the fixed task lists.")
    parser.add_argument("--write", action="store_true", help="overwrite the committed lists")
    if parser.parse_args().write:
        write_splits()
    for split in SPLIT_SIZES:
        print(f"{split}: {len(load_split(split))} tasks match their checksums")


if __name__ == "__main__":
    main()

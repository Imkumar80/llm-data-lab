"""Draw the README charts of the tool_sim dev run as SVG, using only the standard library.

python examples/tool_sim/plot_results.py            # rewrite the charts
"""

from __future__ import annotations

import csv
from html import escape
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "docs" / "assets" / "tool_sim_dev"
THEMES = {
    "light": {
        "surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e4e4e4",
        "zero": "#8a8a8a", "gray": "#a3a3a3", "blue": "#257de0", "orange": "#f47230",
    },
    "dark": {
        "surface": "#0d1117", "text": "#efefef", "muted": "#a5a5a5", "grid": "#2b3036",
        "zero": "#8a8a8a", "gray": "#7d8590", "blue": "#338ced", "orange": "#e76624",
    },
}  # fmt: skip
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH = 860
STRICT = "strict_pass@1"
SEEDS = ("42", "43", "44")
SEED_NOTE = "Lines: 95% intervals over tasks."

ARMS = [
    ("base", "Base model", "no training"),
    ("raw", "Raw", "all attempts"),
    ("raw_part", "Raw, random part", "same tokens as curated"),
    ("passes", "Passes only", "no other cleaning"),
    ("passes_part", "Passes, random part", "same tokens as curated"),
    ("curated", "Curated", "llm-data-lab"),
    ("curated_long", "Curated, longer", "same steps as passes only"),
    ("curated_dpo", "Curated, then DPO", "76 pairs"),
]
FAILURES_KEPT = {"base", "raw", "raw_part"}
QUESTIONS = [
    ("curated", "raw", "Curated vs raw", "all attempts"),
    ("curated", "raw_part", "Curated vs raw, random part", "same trained-on tokens"),
    ("curated", "passes_part", "Curated vs passes, random part", "same trained-on tokens"),
    ("curated_long", "passes", "Curated, longer vs passes only", "same training steps"),
]
TASK_TYPES = [
    ("cancel_order", "Cancel an order"),
    ("order_status", "Check order status"),
    ("refund_item", "Refund an item"),
    ("change_address", "Change an address"),
    ("replace_order", "Replace an order"),
    ("buy_cheapest", "Buy the cheapest match"),
    ("spend_total", "Total a customer's spending"),
    ("cancel_by_product", "Cancel by product name"),
    ("decline_shipped", "Refuse: order already shipped"),
    ("decline_refund", "Refuse: refund not allowed"),
    ("decline_other_customer", "Refuse: other customer's order"),
]


def read(name: str, keys: tuple[str, ...], value: str) -> dict:
    with open(ASSETS / name, encoding="utf-8", newline="") as file:
        return {
            tuple(row[key] for key in keys): tuple(
                float(row[column]) for column in (value, "ci_low", "ci_high")
            )
            for row in csv.DictReader(file)
        }


class Chart:
    def __init__(self, theme: str, height: int, title: str, subtitle: str) -> None:
        self.colors, self.height, self.title = THEMES[theme], height, title
        self.parts: list[str] = []
        self.text(24, 36, title, size=19, weight=600)
        self.text(24, 59, subtitle, size=13, color="muted")

    def text(self, x, y, value, size=13, color="text", anchor="start", weight=400) -> None:
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{self.colors[color]}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    def line(self, x1, y1, x2, y2, color, width=1.0) -> None:
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{self.colors[color]}" stroke-width="{width}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, color, radius=6) -> None:
        self.parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{self.colors[color]}" '
            f'stroke="{self.colors["surface"]}" stroke-width="2"/>'
        )

    def bar(self, x, y, width, height, color) -> None:
        right, bottom = x + width, y + height
        self.parts.append(
            f'<path d="M{x:.1f},{y:.1f}H{right - 4:.1f}Q{right:.1f},{y:.1f} {right:.1f},{y + 4:.1f}'
            f"V{bottom - 4:.1f}Q{right:.1f},{bottom:.1f} {right - 4:.1f},{bottom:.1f}"
            f'H{x:.1f}Z" fill="{self.colors[color]}"/>'
        )

    def legend(self, y, items) -> None:
        x = 24.0
        for color, label in items:
            self.dot(x + 6, y - 4.5, color)
            self.text(x + 18, y, label)
            x += 48 + 7.4 * len(label)

    def svg(self) -> str:
        body = "\n".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{self.height}" '
            f'viewBox="0 0 {WIDTH} {self.height}" role="img" font-family="{FONT}">\n'
            f"<title>{escape(self.title)}</title>\n"
            f'<rect width="100%" height="100%" rx="8" fill="{self.colors["surface"]}"/>\n'
            f"{body}\n</svg>\n"
        )


def signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", "\u2212") if value else "0.0"


def each_seed(values: dict, key: tuple[str, ...], show=str) -> str:
    return " \u00b7 ".join(show(values[(seed, *key)][0]) for seed in SEEDS)


def scores_chart(theme: str) -> str:
    scores = read("scores.csv", ("arm", "task_type", "metric"), "percent")
    chart = Chart(
        theme, 504, "Models trained only on passing attempts had the highest pass rates",
        "Strict pass rate on 200 simulated shop tasks, Qwen3-4B with LoRA, average of three training seeds",
    )  # fmt: skip
    chart.legend(90, [("blue", "Passing attempts only"), ("gray", "Failed attempts kept, or no training")])
    seeds = read("scores_by_seed.csv", ("seed", "arm", "task_type", "metric"), "percent")
    left, scale, top, step = 262, 4.4, 112, 40
    bottom = top + step * len(ARMS)
    for tick in range(0, 101, 25):
        chart.line(left + tick * scale, top, left + tick * scale, bottom, "grid")
        chart.text(left + tick * scale, bottom + 19, f"{tick}%", 12, "muted", "middle")
    for index, (arm, name, note) in enumerate(ARMS):
        value, low, high = scores[arm, "all", STRICT]
        y = top + step * index + step / 2
        chart.text(left - 14, y - 1, name, 14, anchor="end", weight=600 if arm == "curated" else 400)
        chart.text(left - 14, y + 14, note, 11.5, "muted", "end")
        chart.bar(left, y - 10, value * scale, 20, "gray" if arm in FAILURES_KEPT else "blue")
        chart.line(left + low * scale, y, left + high * scale, y, "text", 1.5)
        chart.text(left + high * scale + 10, y + 5, f"{value:.1f}%", 14, weight=600)
        if arm != "base":
            chart.text(WIDTH - 24, y + 5, each_seed(seeds, (arm, "all", STRICT)), 12.5, "muted", "end")
    chart.text(WIDTH - 24, top - 8, "Each seed, %", 12, "muted", "end")
    chart.text(24, bottom + 45, SEED_NOTE + " The right column shows how much training again changed the score.", 12, "muted")
    chart.text(24, bottom + 62, "The two raw arms also train on tool outputs, so they differ in more than the failed attempts.", 12, "muted")
    return chart.svg()


def differences_chart(theme: str) -> str:
    values = read("differences.csv", ("arm", "minus", "task_type", "metric"), "points")
    chart = Chart(
        theme, 420, "Curated data beat raw data, but not a same-size set of passing attempts",
        "Difference in strict pass rate, in points, average of three training seeds. Comparisons chosen before training.",
    )  # fmt: skip
    chart.legend(90, [("blue", "All 200 tasks"), ("orange", "146 tasks that can be completed")])
    seeds = read("differences_by_seed.csv", ("seed", "arm", "minus", "task_type", "metric"), "points")
    left, zero, scale, top, step = 262, 340, 13.6, 112, 62
    bottom = top + step * len(QUESTIONS)
    for tick in range(-5, 26, 5):
        x = zero + tick * scale
        chart.line(x, top, x, bottom, "zero" if tick == 0 else "grid", 1.5 if tick == 0 else 1)
        chart.text(x, bottom + 19, signed(tick).removesuffix(".0") if tick else "0", 12, "muted", "middle")
    for index, (arm, other, name, note) in enumerate(QUESTIONS):
        y = top + step * index + step / 2
        chart.text(left - 14, y - 1, name, 14, anchor="end")
        chart.text(left - 14, y + 14, note, 11.5, "muted", "end")
        for offset, group, color in ((-11, "all", "blue"), (11, "non_refusal", "orange")):
            value, low, high = values[arm, other, group, STRICT]
            chart.line(zero + low * scale, y + offset, zero + high * scale, y + offset, color, 2)
            chart.dot(zero + value * scale, y + offset, color)
            chart.text(zero + high * scale + 10, y + offset + 4.5, signed(value), 13, weight=600)
            per_seed = each_seed(seeds, (arm, other, group, STRICT), signed)
            chart.text(WIDTH - 24, y + offset + 4.5, per_seed, 12, "muted", "end")
    chart.text(WIDTH - 24, top - 8, "Each seed, points", 12, "muted", "end")
    chart.text(24, bottom + 45, "A line that crosses 0 means no clear difference. " + SEED_NOTE, 12, "muted")
    return chart.svg()


def task_types_chart(theme: str) -> str:
    scores = read("scores.csv", ("arm", "task_type", "metric"), "percent")
    chart = Chart(
        theme, 562, "The gains are in a few task types, and two kinds of refusal still always fail",
        "Strict pass rate by task type, 18 or 19 tasks each, average of three training seeds",
    )  # fmt: skip
    chart.legend(90, [("gray", "Raw"), ("blue", "Curated")])
    left, scale, top, step = 262, 5.2, 112, 34
    bottom = top + step * len(TASK_TYPES)
    for tick in range(0, 101, 25):
        chart.line(left + tick * scale, top, left + tick * scale, bottom, "grid")
        chart.text(left + tick * scale, bottom + 19, f"{tick}%", 12, "muted", "middle")
    for index, (task_type, name) in enumerate(TASK_TYPES):
        raw, curated = (scores[arm, task_type, STRICT][0] for arm in ("raw", "curated"))
        y = top + step * index + step / 2
        chart.text(left - 18, y + 5, name, 13.5, anchor="end")
        if raw == curated:
            chart.dot(left + raw * scale, y, "gray", 9)
        else:
            chart.line(left + raw * scale, y, left + curated * scale, y, "gray", 2)
            chart.dot(left + raw * scale, y, "gray")
        chart.dot(left + curated * scale, y, "blue")
        change = curated - raw
        label = "same" if change == 0 else f"{signed(round(change))[:-2]}"
        chart.text(WIDTH - 24, y + 5, label, 13, "text" if change else "muted", "end", 600 if change else 400)
    chart.text(WIDTH - 24, top - 8, "Change, points", 12, "muted", "end")
    chart.text(24, bottom + 45, "Shipped orders: neither model changed the order. Curated also gave the right reason and code.", 12, "muted")
    chart.text(24, bottom + 62, "Few tasks per type, so single rows are rough.", 12, "muted")
    return chart.svg()


CHARTS = {"scores": scores_chart, "differences": differences_chart, "task_types": task_types_chart}


def build() -> dict[str, str]:
    return {
        f"{name}-{theme}.svg": draw(theme) for name, draw in CHARTS.items() for theme in THEMES
    }


if __name__ == "__main__":
    for filename, content in build().items():
        (ASSETS / filename).write_text(content, encoding="utf-8", newline="\n")
        print(ASSETS / filename)

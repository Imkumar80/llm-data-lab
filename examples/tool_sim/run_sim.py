"""Let a model attempt the simulated tasks and save every attempt as a trace.

    python examples/tool_sim/run_sim.py --model Qwen/Qwen3-4B --revision MODEL_COMMIT \
        --split train --limit 30 --attempts 4 --output traces/pilot.jsonl

Running the same command again continues where it stopped. The output works with
``llm-data-lab ingest --adapter openai_jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from checker import check, outcome_passed
from shop import SYSTEM_PROMPT, TOOLS, FaultInjector, Shop, argument_problem, run_tool
from tasks import SPLIT_SIZES, Task, load_split

# Qwen's recommended settings with thinking off.
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL)
_PARTS_RE = re.compile(
    r'\s*\{\s*"name"\s*:\s*"(?P<name>[^"]*)"\s*,\s*"arguments"\s*:\s?(?P<arguments>.*)\}\s*',
    re.DOTALL,
)
# The same template renders training data, so both show the model exactly the same tokens.
TEMPLATE = Path(__file__).parents[1] / "trl_integrations" / "qwen3_no_think.jinja"
# What the model may see. Everything else in a saved message is for us only.
_VISIBLE = ("role", "content", "tool_calls", "tool_call_id")

# Takes (messages, seed) per conversation; returns (text, hit the token limit, prompt tokens,
# generated tokens) for each.
Generate = Callable[[list[tuple[list[dict[str, Any]], int]]], list[tuple[str, bool, int, int]]]


def derive_seed(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode("utf-8")).digest()[:6], "big")


def parse_output(text: str, turn: int) -> dict[str, Any]:
    """Split generated text into content and tool calls.

    Malformed arguments stay as the exact text the model produced. ``raw_output`` always
    keeps the whole generation.
    """
    calls = []
    for number, match in enumerate(_CALL_RE.finditer(text)):
        body = match.group(1)
        name, arguments = "", body
        try:
            parsed = json.loads(body)
        except (ValueError, RecursionError):
            parts = _PARTS_RE.fullmatch(body)
            if parts:
                name, arguments = parts["name"], parts["arguments"]
        else:
            if isinstance(parsed, dict) and isinstance(parsed.get("name"), str):
                name, arguments = parsed["name"], parsed.get("arguments", body)
        calls.append(
            {
                "id": f"call_{turn}_{number}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    message: dict[str, Any] = {
        "role": "assistant",
        "content": _CALL_RE.sub("", text).strip(),
        "raw_output": text,
    }
    if calls:
        message["tool_calls"] = calls
    return message


def visible_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in message.items() if k in _VISIBLE} for message in messages]


class Attempt:
    """One conversation about one task, on its own copy of the shop."""

    def __init__(
        self, task: Task, number: int, *, run_seed: int, fault_rate: float, max_turns: int,
        retry: int = 0,
    ) -> None:
        self.task, self.number, self.max_turns = task, number, max_turns
        self.retry = retry
        self.seed = derive_seed(run_seed, task.task_id, number)
        self.fault_rate = fault_rate
        self.shop = Shop(task.world)
        self.faults = FaultInjector(fault_rate, derive_seed("faults", self.seed))
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task.message},
        ]
        self.turns = 0
        self.stop: str | None = None
        self.error: str | None = None
        self.prompt_tokens = self.generated_tokens = 0
        self.seconds = 0.0

    def request(self) -> tuple[list[dict[str, Any]], int]:
        return visible_messages(self.messages), derive_seed(self.seed, self.turns)

    def fail_harness(self, exc: Exception) -> None:
        self.stop, self.error = "harness_error", type(exc).__name__

    def receive(self, text: str, truncated: bool) -> None:
        """Add one model turn, run its tools, and decide whether the attempt is over."""
        message = parse_output(text, self.turns)
        self.messages.append(message)
        self.turns += 1
        for call in message.get("tool_calls", []):
            function = call["function"]
            if isinstance(function["arguments"], str):
                answer, details = (
                    "Error: the tool call was not valid JSON with a name and an arguments object.",
                    {"is_error": True},
                )
                problem = "malformed"
            else:
                problem = argument_problem(function["name"], function["arguments"])
                # Faults hit only calls that would have reached the shop.
                answer, details = run_tool(
                    self.shop, function["name"], function["arguments"],
                    None if problem else self.faults,
                )
            if problem:
                details["call_problem"] = problem
            self.messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": answer, **details}
            )
        if truncated:
            self.stop = "token_limit"
        elif "tool_calls" not in message:
            self.stop = "final_reply"
        elif self.turns >= self.max_turns:
            self.stop = "turn_limit"

    def record(self, run: dict[str, Any]) -> dict[str, Any]:
        """Build the trace. The expected result is never part of it."""
        if self.stop == "harness_error":
            verdict, reward, problems = "INFRA", None, []
        else:
            reply = self.messages[-1]["content"] if self.stop == "final_reply" else None
            problems = check(self.task, self.shop.state, reply)
            verdict = "GENUINE_FAIL" if problems else "GENUINE_PASS"
            reward = 0.0 if problems else 1.0
        suffix = f"-r{self.retry}" if self.retry else ""
        return {
            "trajectory_id": f"{self.task.task_id}-a{self.number}{suffix}",
            "source": "tool_sim",
            "note": "SIMULATED: fictional shop and customers",
            "verdict": verdict,
            "reward": reward,
            "outcome_passed": None if verdict == "INFRA" else outcome_passed(problems),
            "tools": TOOLS,
            "messages": self.messages,
            "task_id": self.task.task_id,
            "task_type": self.task.type,
            "attempt": self.number,
            "retry": self.retry,
            "seed": self.seed,
            "stop": self.stop,
            "problems": problems,
            "harness_error": self.error,
            "fault_rate": self.fault_rate,
            "injected_faults": sum("injected_fault" in m for m in self.messages),
            "prompt_token_count": self.prompt_tokens,
            "generated_token_count": self.generated_tokens,
            "seconds": round(self.seconds, 3),
            "model": run["model"],
            "revision": run["revision"],
        }


def run_attempts(
    waiting: Iterator[Attempt], generate: Generate, *, batch_size: int, run: dict[str, Any]
) -> Iterator[dict[str, Any]]:
    """Advance many attempts one turn at a time, yielding each trace when it ends."""
    active: list[Attempt] = []
    while True:
        while len(active) < batch_size and (attempt := next(waiting, None)):
            active.append(attempt)
        if not active:
            return
        started = time.perf_counter()
        try:
            replies = generate([attempt.request() for attempt in active])
        except Exception as exc:  # The whole batch is lost, but none of it is the model's fault.
            for attempt in active:
                attempt.fail_harness(exc)
                yield attempt.record(run)
            raise
        share = (time.perf_counter() - started) / len(active)
        for attempt, (text, truncated, prompt_tokens, generated_tokens) in zip(active, replies):
            attempt.seconds += share
            attempt.prompt_tokens = prompt_tokens
            attempt.generated_tokens += generated_tokens
            try:
                attempt.receive(text, truncated)
            except Exception as exc:
                attempt.fail_harness(exc)
            if attempt.stop:
                yield attempt.record(run)
        active = [attempt for attempt in active if not attempt.stop]


def read_finished(path: Path) -> dict[tuple[str, int], tuple[int, str]]:
    """Return the last (retry, verdict) per attempt, removing a half-written last line."""
    if not path.exists():
        return {}
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
        path.write_bytes(data)
    finished = {}
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        finished[row["task_id"], row["attempt"]] = (row["retry"], row["verdict"])
    return finished


def check_run_file(path: Path, run: dict[str, Any]) -> None:
    """Save the settings on the first run; refuse to mix settings afterwards."""
    if not path.exists():
        path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        return
    previous = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(k for k in previous.keys() | run.keys() if previous.get(k) != run.get(k))
    if changed:
        raise ValueError(f"{path} was started with different {', '.join(changed)}")


def pick_fault_tasks(tasks: list[Task], every: int, seed: int) -> set[str]:
    """Pick one random task from every group of ``every`` tasks of the same type.

    Each type gets the same share, so results with and without faults can be compared. Adding
    tasks at the end does not change the earlier picks.
    """
    picked, counts = set(), Counter()
    for task in tasks if every else []:
        group, place = divmod(counts[task.type], every)
        counts[task.type] += 1
        if derive_seed("fault_task", seed, task.type, group) % every == place:
            picked.add(task.task_id)
    return picked


def plan_attempts(
    tasks: list[Task], run: dict[str, Any], finished: dict[tuple[str, int], tuple[int, str]],
    *, retry_infra: bool = False,
) -> list[Attempt]:
    """List the attempts still to run."""
    attempts = []
    fault_tasks = pick_fault_tasks(tasks, run["fault_every"], run["run_seed"])
    for task in tasks:
        for number in range(run["attempts"]):
            retry, verdict = finished.get((task.task_id, number), (-1, ""))
            if retry >= 0 and not (retry_infra and verdict == "INFRA"):
                continue
            attempts.append(
                Attempt(
                    task, number, run_seed=run["run_seed"], retry=retry + 1,
                    fault_rate=run["fault_rate"] if task.task_id in fault_tasks else 0.0, max_turns=run["max_turns"],
                )
            )
    return attempts


def load_generator(model_name: str, revision: str, max_new_tokens: int) -> Generate:
    """Load a model with Transformers and return a batched, individually seeded sampler."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        LogitsProcessor,
        LogitsProcessorList,
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    class SeededSampling(LogitsProcessor):
        """Add Gumbel noise so that taking the maximum equals sampling.

        Each conversation has its own random stream, so its result does not depend on which
        others share the batch, apart from small floating-point differences from padding.
        """

        def __init__(self, seeds: list[int]) -> None:
            self.streams = [torch.Generator("cuda").manual_seed(seed) for seed in seeds]

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            noise = torch.stack(
                [
                    torch.rand(scores.shape[1], generator=stream, device=scores.device)
                    for stream in self.streams
                ]
            )
            return scores.float() - torch.log(-torch.log(noise.clamp(1e-20, 1 - 1e-7)))

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side="left")
    tokenizer.chat_template = TEMPLATE.read_text(encoding="utf-8")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    stop_ids = model.generation_config.eos_token_id
    stop_ids = set(stop_ids if isinstance(stop_ids, list) else [stop_ids])
    # Greedy search over the noisy scores; the sampling settings are applied below.
    model.generation_config.update(do_sample=False, temperature=None, top_p=None, top_k=None)

    def generate(requests: list[tuple[list[dict[str, Any]], int]]) -> Any:
        prompts = [
            tokenizer.apply_chat_template(
                messages, tools=TOOLS, add_generation_prompt=True, tokenize=False
            )
            for messages, _ in requests
        ]
        batch = tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            output = model.generate(
                **batch,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                logits_processor=LogitsProcessorList(
                    [
                        TemperatureLogitsWarper(SAMPLING["temperature"]),
                        TopKLogitsWarper(SAMPLING["top_k"]),
                        TopPLogitsWarper(SAMPLING["top_p"]),
                        SeededSampling([seed for _, seed in requests]),
                    ]
                ),
            )[:, batch["input_ids"].shape[1]:].tolist()
        results = []
        for ids, mask in zip(output, batch["attention_mask"]):
            end = next((i for i, token in enumerate(ids) if token in stop_ids), None)
            kept = ids if end is None else ids[:end]
            results.append(
                (tokenizer.decode(kept, skip_special_tokens=False), end is None,
                 int(mask.sum()), len(kept))
            )
        return results

    return generate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulated tool-calling traces.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--split", choices=sorted(SPLIT_SIZES), required=True,
                        help="use only train traces as training data")
    parser.add_argument("--limit", type=int, help="use only the first N tasks")
    parser.add_argument("--attempts", type=int, default=4, help="attempts per task")
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--max-new-tokens", type=int, default=512, help="per turn")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=SAMPLING["temperature"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fault-every", type=int, default=0,
                        help="inject faults into one random task in every N of the same type; "
                             "0 turns faults off")
    parser.add_argument("--fault-rate", type=float, default=0.25,
                        help="chance that a tool call fails in those tasks")
    parser.add_argument("--retry-infra", action="store_true", help="retry INFRA attempts")
    parser.add_argument("--output", type=Path, required=True, help=".jsonl file to append to")
    args = parser.parse_args()

    run = {
        "model": args.model, "revision": args.revision, "split": args.split,
        "attempts": args.attempts, "max_turns": args.max_turns,
        "max_new_tokens": args.max_new_tokens, "run_seed": args.seed,
        "fault_every": args.fault_every, "fault_rate": args.fault_rate,
        "thinking": False, "chat_template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
        "sampling": {**SAMPLING, "temperature": args.temperature}, "system_prompt": SYSTEM_PROMPT, "tools": TOOLS,
    }
    tasks = load_split(args.split, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    check_run_file(args.output.with_suffix(".run.json"), run)
    attempts = plan_attempts(tasks, run, read_finished(args.output), retry_infra=args.retry_infra)
    print(f"{len(attempts)} attempts to run; {len(tasks) * args.attempts} in total")
    if not attempts:
        return
    generate = load_generator(args.model, args.revision, args.max_new_tokens)
    started = time.perf_counter()
    with args.output.open("a", encoding="utf-8", newline="\n") as stream:
        traces = run_attempts(iter(attempts), generate, batch_size=args.batch_size, run=run)
        for count, trace in enumerate(traces, 1):
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{count}/{len(attempts)} {trace['trajectory_id']}: {trace['verdict']} "
                  f"{','.join(trace['problems'])} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()

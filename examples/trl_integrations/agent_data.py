"""Turn exported conversations into token IDs and loss masks for TRL.

Rows are read directly rather than through ``datasets``, so tool arguments keep their
exact shape: TRL removes null values from nested columns, and some ``datasets``
versions add null keys when arguments differ between rows.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from training_run import step_options

from llm_data_lab.pipeline import read_jsonl

BUNDLED_TEMPLATE = Path(__file__).with_name("qwen3_no_think.jinja")
EMPTY_THINK = "<think>\n\n</think>\n\n"
LOW_SPACE_GB = 20
Encoded = tuple[list[int], list[int]]


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read a Parquet or JSONL export."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        rows = list(read_jsonl(path))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def _arguments(value: Any) -> Any:
    """Decode a JSON object stored as text (Parquet); keep malformed arguments as text."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except ValueError:
            return value
        if isinstance(decoded, dict):
            return decoded
    return value


def clean_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop the empty fields Parquet adds and give tool arguments one form."""
    cleaned = []
    for message in messages:
        item = {name: value for name, value in message.items() if value is not None}
        item.setdefault("content", "")
        if item.get("tool_calls"):
            item["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": _arguments(call["function"]["arguments"]),
                    },
                }
                for call in item["tool_calls"]
            ]
        cleaned.append(item)
    return cleaned


def message_masks(
    messages: Sequence[dict[str, Any]], masks: Sequence[int] | None, *,
    train_on_tool_outputs: bool = False,
) -> list[int]:
    """Validate exported masks, or train on every assistant message when there are none."""
    assistant = [int(message["role"] == "assistant") for message in messages]
    if masks is None:
        return assistant
    if len(masks) != len(messages) or any(value not in (0, 1) for value in masks):
        raise ValueError("loss masks must hold one 0 or 1 per message")
    roles = {"assistant", "tool"} if train_on_tool_outputs else {"assistant"}
    if any(mask and message["role"] not in roles for message, mask in zip(messages, masks)):
        raise ValueError(
            "loss masks select a message that is not from the assistant; these scripts train "
            "on assistant messages only, so curate with mask_tool_observations: true. "
            "--train-on-tool-outputs allows tool messages, for use as a control"
        )
    return list(masks)


class ConversationEncoder:
    """Tokenize conversations and mark the tokens that should be trained on.

    The template needs ``{% generation %}`` markers around the part of each assistant message
    that the model writes. It becomes the tokenizer's template, so it is saved with the trained
    adapter; serve and evaluate the model with it. Apart from empty think blocks, it must
    render the same text as the tokenizer's original template.
    """

    def __init__(self, tokenizer: Any, template_path: Path | None = None) -> None:
        self.tokenizer = tokenizer
        self.original = tokenizer.chat_template or ""
        if template_path is not None or "endgeneration" not in self.original:
            path = template_path or BUNDLED_TEMPLATE
            tokenizer.chat_template = path.read_text(encoding="utf-8")

    def prompt(self, messages: list[dict[str, Any]], tools: list[Any] | None) -> list[int]:
        """Return the tokens the model is given before it writes the next message."""
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=True
        )["input_ids"]

    def _check_template(self, messages: list[dict[str, Any]], tools: list[Any] | None) -> None:
        used, original = (
            self.tokenizer.apply_chat_template(
                messages, tools=tools, tokenize=False, chat_template=template
            ).replace(EMPTY_THINK, "")
            for template in (None, self.original)
        )
        if used != original:
            raise ValueError(
                "the training template renders differently from the tokenizer's own template. "
                "If the row contains reasoning, use --chat-template with qwen3_generation.jinja; "
                "for a model other than Qwen3, use a marked version of its template"
            )

    def encode(
        self, messages: list[dict[str, Any]], masks: list[int], tools: list[Any] | None
    ) -> Encoded:
        """Return token IDs and a same-length 0/1 mask of the trained-on tokens."""
        marked_roles = {"assistant"}
        extra = {}
        if any(mask and message["role"] == "tool" for message, mask in zip(messages, masks)):
            marked_roles.add("tool")
            extra["mark_tool_outputs"] = True
        # Leading whitespace would merge with the line breaks that end the prompt.
        messages = [
            {**message, "content": message["content"].lstrip()}
            if message["role"] == "assistant" and isinstance(message["content"], str)
            else message
            for message in messages
        ]
        self._check_template(messages, tools)
        marked = self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, return_dict=True,
            return_assistant_tokens_mask=True, **extra,
        )
        ids = marked["input_ids"]
        token_mask = [int(value) for value in marked["assistant_masks"]]

        # Each run of 1s is one message, because the text between messages is never marked.
        starts = [i for i, v in enumerate(token_mask) if v and (i == 0 or not token_mask[i - 1])]
        wanted = [mask for message, mask in zip(messages, masks) if message["role"] in marked_roles]
        if len(starts) != len(wanted):
            raise ValueError("the chat template did not mark every trained-on message")
        for start, mask in zip(starts, wanted):
            if not mask:
                end = start
                while end < len(token_mask) and token_mask[end]:
                    token_mask[end] = 0
                    end += 1
        return ids, token_mask


def _tools(row: dict[str, Any]) -> list[Any] | None:
    tools = row.get("tools")
    return (json.loads(tools) if isinstance(tools, str) else tools) or None


def _calls_undefined_tools(row: dict[str, Any], fields: Sequence[str]) -> bool:
    return not _tools(row) and any(
        message.get("tool_calls") for field in fields for message in row[field]
    )


def _finish(rows: list[Any], total: int, counts: Counter[str]) -> None:
    print(f"Prepared {len(rows)} of {total} rows; notes: {dict(counts) or 'none'}")
    if not rows:
        raise ValueError(f"No trainable rows left: {dict(counts)}")


def encode_sft(
    rows: list[dict[str, Any]], encoder: ConversationEncoder, max_length: int, *,
    train_on_tool_outputs: bool = False,
) -> tuple[list[dict[str, list[int]]], Counter[str]]:
    """Build TRL's pre-tokenized SFT columns. Rows that do not fit are dropped, not cut."""
    encoded, counts = [], Counter()
    for number, row in enumerate(rows, 1):
        try:
            if not row.get("messages"):
                raise ValueError("'messages' is missing or empty")
            messages = clean_messages(row["messages"])
            masks = message_masks(
                messages, row.get("loss_masks"), train_on_tool_outputs=train_on_tool_outputs
            )
            ids, mask = encoder.encode(messages, masks, _tools(row))
        except ValueError as exc:
            raise ValueError(f"Row {number}: {exc}") from exc
        counts["tool_calls_without_definitions"] += _calls_undefined_tools(row, ["messages"])
        if len(ids) > max_length:
            counts["dropped_too_long"] += 1
        elif not any(mask):
            counts["dropped_nothing_to_train"] += 1
        else:
            encoded.append({"input_ids": ids, "assistant_masks": mask})
    counts = +counts
    _finish(encoded, len(rows), counts)
    return encoded, counts


def encode_dpo(
    rows: list[dict[str, Any]], encoder: ConversationEncoder, max_length: int
) -> tuple[list[dict[str, list[int]]], Counter[str]]:
    """Build DPO token columns plus a loss mask for each completion."""
    encoded, counts = [], Counter()
    for number, row in enumerate(rows, 1):
        item: dict[str, list[int]] = {}
        try:
            tools = _tools(row)
            prompt = clean_messages(row["prompt"])
            item["prompt_ids"] = encoder.prompt(prompt, tools)
            size = len(item["prompt_ids"])
            for side in ("chosen", "rejected"):
                completion = clean_messages(row[side])
                masks = message_masks(completion, row.get(f"{side}_loss_masks"))
                ids, mask = encoder.encode(
                    prompt + completion, [0] * len(prompt) + masks, tools
                )
                if ids[:size] != item["prompt_ids"]:
                    raise ValueError(f"the {side} conversation does not start with the prompt")
                item[f"{side}_ids"] = ids[size:]
                item[f"{side}_mask"] = mask[size:]
        except ValueError as exc:
            raise ValueError(f"Row {number}: {exc}") from exc
        counts["tool_calls_without_definitions"] += _calls_undefined_tools(
            row, ["chosen", "rejected"]
        )
        if size + max(len(item["chosen_ids"]), len(item["rejected_ids"])) > max_length:
            counts["dropped_too_long"] += 1
        elif not any(item["chosen_mask"]) or not any(item["rejected_mask"]):
            counts["dropped_nothing_to_train"] += 1
        else:
            encoded.append(item)
    counts = +counts
    _finish(encoded, len(rows), counts)
    return encoded, counts


def build_parser(description: str, *, learning_rate: float) -> argparse.ArgumentParser:
    """Options shared by the SFT and DPO scripts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--prepared", type=Path, required=True, help=".parquet or .jsonl export")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-prepared", type=Path,
                        help="export to compute the validation loss on; never dev or test tasks")
    parser.add_argument("--checkpoints", type=int, default=10,
                        help="evenly spaced checkpoints; optimizer state is kept in the last only")
    parser.add_argument("--resume", action="store_true",
                        help="continue an unfinished run, or start it if there is none")
    parser.add_argument("--chat-template", type=Path,
                        help="template with generation markers; default: Qwen3 with thinking off")
    parser.add_argument("--max-length", type=int, default=4096, help="longer rows are dropped")
    parser.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                        help="faster, but needs more GPU memory")
    parser.add_argument("--learning-rate", type=float, default=learning_rate)
    parser.add_argument("--lora-r", type=int, default=16, help="0 trains all weights")
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def bf16_supported() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.is_bf16_supported()


def training_options(args: argparse.Namespace) -> dict[str, Any]:
    """TrainingArguments shared by both trainers, with precision set explicitly."""
    return {
        "output_dir": str(args.output_dir),
        "max_length": args.max_length,
        "max_steps": args.max_steps,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "bf16": bf16_supported(),
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "logging_steps": 1 if 0 < args.max_steps <= 50 else 10,
        "seed": args.seed,
        "report_to": "none",
        **step_options(args),
    }


def lora_config(args: argparse.Namespace) -> Any:
    """Return a LoRA config that records the base revision, or None for full fine-tuning."""
    if args.lora_r <= 0:
        return None
    from peft import LoraConfig

    return LoraConfig(
        task_type="CAUSAL_LM",
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules="all-linear",
        revision=args.revision,
    )


def _on_wsl() -> bool:
    return "microsoft" in platform.release().lower()


def _c_drive() -> Path | None:
    """Find where WSL mounts the Windows C: drive."""
    for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
        source, target, _, options = line.split()[:4]
        if source.upper().startswith("C:") or "path=C:" in options:
            return Path(target)
    return None


def _same_disk(first: Path, second: Path) -> bool:
    return first.stat().st_dev == second.stat().st_dev


def report_model_cache() -> None:
    """Print where models are downloaded and warn about space before loading one."""
    from huggingface_hub.constants import HF_HUB_CACHE

    cache = Path(HF_HUB_CACHE).expanduser().resolve()
    existing = next(path for path in (cache, *cache.parents) if path.exists())
    free_gb = shutil.disk_usage(existing).free / 1e9
    print(f"Model cache: {cache} ({free_gb:.0f} GB free)")
    if free_gb < LOW_SPACE_GB:
        print(f"WARNING: less than {LOW_SPACE_GB} GB is free for the model cache")
    if not _on_wsl():
        return
    c_drive = _c_drive()
    if c_drive is not None and _same_disk(existing, c_drive):
        print("WARNING: the model cache is on C:; set HF_HUB_CACHE to use another drive")
    elif _same_disk(existing, Path("/")):
        message = (
            "WARNING: the model cache is on the WSL Linux disk, a file on a Windows drive "
            "(usually C:), so the real limit is that drive's free space"
        )
        if c_drive is not None:
            message += f"; C: has {shutil.disk_usage(c_drive).free / 1e9:.0f} GB free"
        print(f"{message}. Set HF_HUB_CACHE to use another drive")


def load_model(args: argparse.Namespace, *, frozen_base: bool) -> Any:
    """Load the base model. Weights that are trained stay in 32-bit under bf16 autocast."""
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch.bfloat16 if frozen_base and bf16_supported() else torch.float32
    return AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype)

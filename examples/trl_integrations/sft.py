"""Fine-tune with TRL's SFTTrainer on curated trajectories or sft-prepare output."""

from __future__ import annotations

import argparse
from typing import Any

from agent_data import (
    ConversationEncoder,
    build_parser,
    encode_sft,
    load_model,
    lora_config,
    read_rows,
    report_model_cache,
    training_options,
)
from training_run import start_record, train_and_record


def build_trainer(
    args: argparse.Namespace, rows: list[dict[str, Any]], model: Any, tokenizer: Any,
    val_rows: list[dict[str, Any]] | None = None, counts: dict[str, Any] | None = None,
) -> Any:
    """Create the trainer from rows that hold ``messages``."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    encoder = ConversationEncoder(tokenizer, args.chat_template)
    encoded, notes = encode_sft(
        rows, encoder, args.max_length, train_on_tool_outputs=args.train_on_tool_outputs
    )
    if counts is not None:
        counts["train"] = {
            "given": len(rows), "used": len(encoded), **notes,
            "tokens": sum(len(row["input_ids"]) for row in encoded),
            "trained_on_tokens": sum(sum(row["assistant_masks"]) for row in encoded),
        }
    # The validation loss always covers assistant tokens only, so it compares between runs.
    val = encode_sft(val_rows, encoder, args.max_length)[0] if val_rows else None
    # TRL skips its own tokenization when input_ids is present, and its collator turns
    # assistant_masks into labels. assistant_only_loss is therefore not needed.
    return SFTTrainer(
        model=model,
        args=SFTConfig(**training_options(args)),
        train_dataset=Dataset.from_list(encoded),
        eval_dataset=Dataset.from_list(val) if val else None,
        processing_class=tokenizer,
        peft_config=lora_config(args),
    )


def main() -> None:
    parser = build_parser(__doc__, learning_rate=2e-5)
    parser.add_argument("--train-on-tool-outputs", action="store_true",
                        help="allow loss masks that select tool messages; for controls only")
    args = parser.parse_args()
    try:
        import peft  # noqa: F401
        import trl  # noqa: F401
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit('Install the optional stack with `pip install -e ".[trl]"`.') from exc

    rows = read_rows(args.prepared)
    val_rows = read_rows(args.val_prepared) if args.val_prepared else None
    record = start_record(args)
    report_model_cache()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = load_model(args, frozen_base=args.lora_r > 0)
    counts: dict[str, Any] = {}
    trainer = build_trainer(args, rows, model, tokenizer, val_rows, counts)
    train_and_record(trainer, args, record, counts)


if __name__ == "__main__":
    main()

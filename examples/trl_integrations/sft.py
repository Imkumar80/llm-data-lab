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


def build_trainer(
    args: argparse.Namespace, rows: list[dict[str, Any]], model: Any, tokenizer: Any
) -> Any:
    """Create the trainer from rows that hold ``messages``."""
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    encoder = ConversationEncoder(tokenizer, args.chat_template)
    encoded, _ = encode_sft(rows, encoder, args.max_length)
    # TRL skips its own tokenization when input_ids is present, and its collator turns
    # assistant_masks into labels. assistant_only_loss is therefore not needed.
    return SFTTrainer(
        model=model,
        args=SFTConfig(**training_options(args)),
        train_dataset=Dataset.from_list(encoded),
        processing_class=tokenizer,
        peft_config=lora_config(args),
    )


def main() -> None:
    args = build_parser(__doc__, learning_rate=2e-5).parse_args()
    try:
        import peft  # noqa: F401
        import trl  # noqa: F401
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit('Install the optional stack with `pip install -e ".[trl]"`.') from exc

    rows = read_rows(args.prepared)
    report_model_cache()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = load_model(args, frozen_base=args.lora_r > 0)
    trainer = build_trainer(args, rows, model, tokenizer)
    trainer.train()
    trainer.save_model(str(args.output_dir))
    trainer.save_state()


if __name__ == "__main__":
    main()

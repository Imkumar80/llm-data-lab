"""Run TRL's DPOTrainer on curated trajectory pairs or dpo-prepare output."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from agent_data import (
    ConversationEncoder,
    build_parser,
    encode_dpo,
    load_model,
    lora_config,
    read_rows,
    report_model_cache,
    training_options,
)

TEXT_COLUMNS = ("prompt", "chosen", "rejected")


def build_trainer(
    args: argparse.Namespace,
    rows: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    ref_model: Any = None,
) -> Any:
    """Create the trainer from conversational pairs or plain-text pairs."""
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer
    from trl.trainer.dpo_trainer import DataCollatorForPreference
    from trl.trainer.utils import pad

    class MaskedCollator(DataCollatorForPreference):
        """Replace TRL's all-ones completion mask, which DPOTrainer applies in its loss."""

        def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
            batch = super().torch_call(examples)
            masks = [
                torch.tensor([0] * len(example["prompt_ids"]) + example[f"{side}_mask"])
                for side in ("chosen", "rejected")
                for example in examples
            ]
            batch["completion_mask"] = pad(
                masks,
                padding_value=0,
                padding_side="right",
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
            return batch

    class PretokenizedDPOTrainer(DPOTrainer):
        """DPOTrainer has no option to accept tokenized rows, so skip its preparation."""

        def _prepare_dataset(self, dataset: Any, *_: Any, **__: Any) -> Any:
            return dataset

    missing = {column for column in TEXT_COLUMNS if any(not row.get(column) for row in rows)}
    if missing:
        raise ValueError(f"Prepared DPO rows have missing or empty columns: {sorted(missing)}")

    options = training_options(args)
    if all(isinstance(row[column], str) for row in rows for column in TEXT_COLUMNS):
        # dpo-prepare output: plain text with no messages to mask, so TRL handles it as is.
        trainer_class, collator = DPOTrainer, None
        dataset = Dataset.from_list([{name: row[name] for name in TEXT_COLUMNS} for row in rows])
    else:
        encoder = ConversationEncoder(tokenizer, args.chat_template)
        encoded, _ = encode_dpo(rows, encoder, args.max_length)
        trainer_class = PretokenizedDPOTrainer
        collator = MaskedCollator(pad_token_id=tokenizer.pad_token_id)
        dataset = Dataset.from_list(encoded)
        options["remove_unused_columns"] = False  # Keep the mask columns for the collator.
    return trainer_class(
        model=model,
        ref_model=ref_model,
        args=DPOConfig(**options),
        data_collator=collator,
        train_dataset=dataset,
        processing_class=tokenizer,
        # An existing adapter keeps training; TRL uses a frozen copy of it as the reference.
        peft_config=None if isinstance(model, PeftModel) else lora_config(args),
    )


def main() -> None:
    parser = build_parser(__doc__, learning_rate=1e-6)
    parser.add_argument("--adapter", type=Path, help="LoRA adapter from sft.py to continue from")
    args = parser.parse_args()
    try:
        import trl  # noqa: F401
        from peft import PeftModel
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit('Install the optional stack with `pip install -e ".[trl]"`.') from exc

    rows = read_rows(args.prepared)
    report_model_cache()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    uses_lora = args.adapter is not None or args.lora_r > 0
    model = load_model(args, frozen_base=uses_lora)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)
    # Without LoRA, TRL would load a reference model itself and ignore --revision.
    ref_model = None if uses_lora else load_model(args, frozen_base=True)
    trainer = build_trainer(args, rows, model, tokenizer, ref_model)
    trainer.train()
    trainer.save_model(str(args.output_dir))
    trainer.save_state()


if __name__ == "__main__":
    main()

# Optional TRL integrations

`sft.py` and `dpo.py` train with TRL's own trainers on `curate` exports (Parquet or JSONL) or on `sft-prepare`/`dpo-prepare` output. TRL is not a core dependency. Install it with `pip install -e ".[trl]"`; add the `trajectories` extra to run `ingest` and `curate`.

```bash
python examples/trl_integrations/sft.py \
  --prepared data/curated/sft_trl.train.parquet --model Qwen/Qwen3-0.6B \
  --revision MODEL_COMMIT --output-dir checkpoints/sft

python examples/trl_integrations/dpo.py \
  --prepared data/curated/dpo_pairs.train.parquet --model Qwen/Qwen3-0.6B \
  --revision MODEL_COMMIT --adapter checkpoints/sft --output-dir checkpoints/dpo
```

Both train a LoRA adapter by default; `--lora-r 0` trains all weights. BF16 is used when the GPU supports it. With `--adapter`, DPO continues that adapter and uses a frozen copy as the reference model, which TRL also saves under `ref/`. Without it, DPO starts a new adapter from the base model. See `--help` for the other options.

Before loading a model, both scripts print the Hugging Face cache path and its free space, and warn when space is low. On WSL they also warn when the cache is on `C:` or on the Linux disk, which is a file on a Windows drive. Set `HF_HUB_CACHE` to move the cache.

## What the model sees and trains on

- **Tools:** definitions in `tools` go into the prompt through the chat template. If rows call tools that have no definitions, the script prints how many.
- **Loss masks:** only assistant messages are trained on, and those with a loss mask of 0 are skipped. Tool outputs never count towards the SFT or DPO loss. Rows without masks train on every assistant message.
- **Length:** rows longer than `--max-length` are dropped and counted, never cut.

`agent_data.py` tokenizes the conversations itself, for these reasons (checked against TRL 0.29.1, which the `trl` extra pins):

- `assistant_only_loss` trains on every assistant message and ignores `loss_masks`.
- `DPOTrainer` counts the whole completion, including tool outputs. Its loss does respect a `completion_mask`, so `dpo.py` supplies the right one through a small collator and skips TRL's tokenization. The loss itself is unchanged. Skipping tokenization overrides the private method `_prepare_dataset`, so check it when upgrading TRL.
- TRL removes null values from nested columns, which would change arguments such as `{"section": null}`.

Masking needs a chat template with `{% generation %}` markers. The default, `qwen3_no_think.jinja`, is for Qwen3 with thinking off: every assistant step starts with an empty think block, as in the generation prompt, and the block is not trained on. For rows with reasoning, pass `--chat-template examples/trl_integrations/qwen3_generation.jinja`; for other models, pass a marked version of their template. Apart from empty think blocks, every row must render the same text as the tokenizer's own template. The template is saved with the adapter; use it when serving.

Qwen3's template leaves out reasoning from assistant turns before the last user message, so that reasoning is not trained on.

Plain-text pairs from `dpo-prepare` have no messages to mask and go through TRL unchanged.

## Checkpoints and validation

- `--checkpoints N` (default 10) saves N evenly spaced checkpoints. Only the newest keeps the optimizer state.
- `--resume` continues an unfinished run from its newest complete checkpoint. A finished run is never overwritten.
- `--val-prepared FILE` reports a validation loss at the start and at every checkpoint, on assistant tokens only.
- Each output folder gets `run_manifest.json` (settings, data checksums, git commit, package versions, time, GPU memory) and `metrics.jsonl`.
- `--train-on-tool-outputs` (SFT only) accepts loss masks on tool messages, for use as a control. Without it, such rows are refused.

## Smoke run

`tests/fixtures/synthetic_tool_traces.jsonl` holds 12 hand-written, synthetic traces. This checks the pipeline only and says nothing about model quality:

```bash
llm-data-lab ingest tests/fixtures/synthetic_tool_traces.jsonl --adapter openai_jsonl -o data/smoke/catalog.parquet
llm-data-lab curate data/smoke/catalog.parquet -c tests/fixtures/curate.example.yaml -o data/smoke/curated
```

Some of these traces contain reasoning, so add `--chat-template examples/trl_integrations/qwen3_generation.jinja`. Then run the two commands above on `data/smoke/curated` with `--max-steps 6 --gradient-accumulation-steps 1`. This was run with Qwen3-0.6B at revision `c1899de289a04d12100db370d81485cdf75e47ca` on an RTX 6000 Ada, using learning rates of 2e-4 (SFT) and 5e-5 (DPO).

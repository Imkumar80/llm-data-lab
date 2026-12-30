# Command guide

Details for every command. For the short version, start with the [README](../README.md).

The examples assume a copy of the repository, installed for editing as described under [Contributing](../CONTRIBUTING.md#set-up-the-project).

- Agent logs: [`ingest`](#ingest-agent-traces) and [`curate`](#curate-agent-traces), the two halves of `prepare`
- Plain text: [clean, deduplicate, filter and split](#prepare-and-inspect-a-corpus), [token statistics](#tokenizer-aware-statistics), [CPT, SFT and DPO files](#prepare-training-data), [overlap checks](#split-overlap-checks)
- [Reports and reproducibility](#reports-and-reproducibility)

## File format

Input and output files use UTF-8 JSONL: one JSON object per line. Most core commands use a `text` field by default, preserve other fields, and do not need extra packages.

For example, start with `data/raw.jsonl`:

```json
{"text":"A short example document.","source":"sample"}
{"text":"Another document.","source":"sample"}
```

## Prepare and inspect a corpus

Run the core stages explicitly so each intermediate file can be inspected or reused:

```bash
llm-data-lab clean --input data/raw.jsonl --output data/cleaned.jsonl
llm-data-lab dedupe --input data/cleaned.jsonl --output data/deduped.jsonl
llm-data-lab filter --input data/deduped.jsonl --output data/filtered.jsonl --min-chars 200 --max-chars 100000 --min-unique-word-ratio 0.30
llm-data-lab split --input data/filtered.jsonl --train data/train.jsonl --validation data/validation.jsonl --val-fraction 0.02 --seed 42
llm-data-lab stats --input data/filtered.jsonl --output reports/corpus_stats.json
llm-data-lab overlap --split train=data/train.jsonl --split validation=data/validation.jsonl --normalization exact --output reports/overlap.json
llm-data-lab manifest --input data/raw.jsonl --output reports/run_manifest.json --run-name baseline --seed 42 --pipeline-config '{"steps":["clean","dedupe","filter","split"]}'
```

The filter options above are examples, not recommended universal thresholds. Review the rejection report and sample rejected rows before selecting rules for a real corpus. Filtering uses general-purpose length and repetition heuristics; it does not detect language.

Train and validation files should be split after exact deduplication, then checked for overlap. The splitter is deterministic for a given set of documents and seed. It assigns documents using a stable text hash, so assignment does not depend on input order.

## Tokenizer-aware statistics

Install the optional Transformers integration to count tokens with a local tokenizer or model ID:

```bash
python -m pip install -e ".[transformers]"
llm-data-lab stats --input data/filtered.jsonl --tokenizer /path/to/tokenizer --tokenizer-revision abc123 --output reports/token_stats.json
```

The tokenizer revision is optional; pin it when using a remote model ID for reproducibility. Token counts do not add special tokens. Empty or whitespace-only text has zero tokens. Errors identify the record number without printing its contents. The Python API also accepts a tokenizer with `encode(text, add_special_tokens=False)` or a compatible callable.

## Prepare training data

These adapters validate and export data; they do not train a model. Install Transformers for tokenizer loading. You can also pass a tokenizer object directly to the Python API.

**Causal pretraining (CPT)** accepts raw text records and enforces per-document sequence limits plus an optional total token budget:

```bash
llm-data-lab cpt-prepare --input data/filtered.jsonl --output data/cpt.jsonl --tokenizer /path/to/tokenizer --max-sequence-length 256 --token-budget 200000 --overflow-policy truncate --report reports/cpt.json
```

**Supervised fine-tuning (SFT)** accepts records with a `messages` array and requires a tokenizer chat template that returns assistant-token masks:

```bash
llm-data-lab sft-prepare --input data/conversations.jsonl --output data/sft.jsonl --tokenizer /path/to/chat-tokenizer --max-sequence-length 1024 --overflow-policy drop --report reports/sft.json
```

**Direct preference optimization (DPO)** accepts `prompt`, `chosen`, and `rejected` strings:

```bash
llm-data-lab dpo-prepare --input data/preferences.jsonl --output data/dpo.jsonl --tokenizer /path/to/tokenizer --max-sequence-length 1024 --conflict-policy report --report reports/dpo.json
llm-data-lab dpo-overlap --split train=data/dpo_train.jsonl --split validation=data/dpo_validation.jsonl
```

See [data schemas and report contracts](data_schemas.md) for fields, overflow behavior, and Python examples. Optional [TRL examples](../examples/trl_integrations/README.md) train LoRA adapters on prepared data or curated agent traces with TRL's SFT and DPO trainers. The [simulated shop](../examples/tool_sim/README.md) generates tool-calling traces with a code-checked pass or fail, for use with `ingest` and `curate`. The pinned [CPT smoke example](../examples/cpt_smoke/README.md) is an opt-in GPU integration run, not a required install or unit test.

## Ingest agent traces

`ingest` converts OpenAI or Anthropic tool-call conversations (JSONL, one object with a `messages` list per line) into a canonical Parquet catalog. It needs an optional extra:

```bash
python -m pip install -e ".[trajectories]"
llm-data-lab ingest tests/fixtures/sample_traces.jsonl --adapter openai_jsonl -o data/catalog.parquet
```

Each trajectory gets a verdict (`GENUINE_PASS`, `GENUINE_FAIL`, `PENDING`, `VOID`, `INFRA`, or `STALE`), deterministic hashes, and signals such as invalid tool arguments, undeclared tools, and environment errors. Source verdicts are kept, and a missing verdict becomes `PENDING`.

`--scrub` controls secrets, emails, and phone numbers found in raw, URL-encoded, or base64 text:

- `redact` (default): replace each finding with `[REDACTED:<TYPE>]`.
- `quarantine`: mark the trajectory `VOID`. **The original text, including the secret, stays in the catalog.**
- `off`: do not scan.

Scrubbing matches known patterns and is best effort. Trajectory IDs, tool names, and tool-call IDs are not scanned. Review a catalog before sharing it. See the [schema](specs/CANONICAL_SCHEMA.md) for field definitions.

## Curate agent traces

`curate` turns a catalog into training files using a YAML config. It uses the same `[trajectories]` extra.

```bash
llm-data-lab curate data/catalog.parquet -c tests/fixtures/curate.example.yaml -o data/curated
```

Steps run in this order:

1. **Rules:** each [CEL](https://cel.dev) rule in `quarantine_if` checks fields such as `signals.has_env_error`. Every matching rule is recorded, and the first match sets the verdict.
2. **Deduplication:** `exact` or `structural` (same task and tool calls), only among trajectories with the same verdict.
3. **Surgery:** mask everything except assistant steps from the loss (assistant steps already masked stay masked), collapse identical failing retries, and optionally drop thinking.
4. **Split:** all trajectories for one task go to the same split.
5. **Export:** `sft_trl` uses `GENUINE_PASS` only. `dpo_pairs` pairs each `GENUINE_FAIL` with the best `GENUINE_PASS` for the same prompt. Quarantined trajectories are never exported.

The output directory holds `curated.parquet`, the exports, and `audit_report.json` with BLAKE3 checksums, verdict counts, rule hits, and reasons for skipped pairs. Pass `--tokenizer` for real token counts; otherwise the report counts whitespace-separated words. A failed run leaves earlier output untouched. See [export formats](data_schemas.md#trajectory-exports) before training, and the [TRL examples](../examples/trl_integrations/README.md) for SFT and DPO scripts that apply the tool definitions and loss masks.

## Split overlap checks

`overlap` compares exact text across two or more named splits and reports overlap counts and affected split names, never raw documents. Choose one of these explicit policies:

- `exact` (default): compare text as-is.
- `nfc_casefold_whitespace`: apply Unicode NFC normalization, case folding, and whitespace collapsing before comparison.

These checks detect exact text overlap under the chosen policy. They do not detect semantic similarity, paraphrases, or whether a document appeared in model pretraining.

## Reports and reproducibility

Where applicable, cleaning, deduplication, filtering, splitting, token statistics, overlap checks, and adapter reports record SHA-256 input/output checksums, row counts, configuration, and software or tokenizer metadata. Rejection reports summarize reasons and counts without embedding raw examples. New token-statistics, overlap, and adapter report formats declare `schema_version: 1`; existing report keys remain available as audit fields are added.

Deduplication is exact after cleaning; it is not semantic deduplication. Keep source dataset names, revisions, licenses, and checksums with your run records. Do not commit private or licensed data, model weights, credentials, or generated checkpoints.

Corpus statistics and data-quality reports describe the data. They do not establish that preprocessing improves model quality; that requires a controlled, held-out model evaluation.

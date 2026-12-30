# LLM Data Lab

**Convert raw AI-agent logs into SFT and DPO training files, and check them on the way.**

[![Tests](https://github.com/Imkumar80/llm-data-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Imkumar80/llm-data-lab/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

LLM Data Lab reads the conversations your agent already logs, in several common formats, and writes files you can train on. Along the way it redacts secrets and leaves out broken runs and duplicates. It does not judge which good run is better. It also cleans, splits, and checks plain-text JSONL corpora. Reports record what was read, what was written, why records were rejected, and the configuration used. Training stays in Transformers, TRL, or another training library.

The project grew from data curation work in [KannadaSLM](https://github.com/Imkumar80/KannadaSLM). Language-specific rules are configurable and are not applied as universal defaults.

## Quick start

Needs Python 3.11 or newer for agent logs.

```bash
python -m pip install "llm-data-lab[trajectories] @ git+https://github.com/Imkumar80/llm-data-lab.git"
llm-data-lab prepare logs.jsonl -o training_data
```

`logs.jsonl` holds one conversation per line, in OpenAI or Anthropic format, with a label saying whether the agent succeeded:

```json
{"messages": [{"role": "user", "content": "Weather in Goa?"}, {"role": "assistant", "content": "31C and sunny."}], "verdict": "pass"}
```

Include `tools` with your tool definitions if the agent calls any. ShareGPT `conversations`, a `trajectory` list, JSON stored as text, and Harbor's ATIF v1 files are detected too; for Harbor, pass the job folder and the labels come from its results. The command prints what it kept, what it left out, and why, then writes:

| File | Contents |
| --- | --- |
| `sft_trl.train.parquet`, `sft_trl.val.parquet` | Passing conversations, for SFT |
| `dpo_pairs.train.parquet`, `dpo_pairs.val.parquet` | A pass and a fail for the same task, for DPO |
| `curated.parquet` | Every conversation that was kept, with its verdict |
| `audit_report.json` | Counts, checksums, and settings |

**No `verdict`?** Use `--label-field resolved` if a field named `resolved` holds true or false, or pass or fail; `--pass-reward 1` if your logs have a `reward`; or `--unlabelled pass` if every conversation is a good example. Unreadable lines are skipped and listed. See [how it did on eight public log sources](docs/real_logs_report.md). To change the rules, copy the [default config](src/llm_data_lab/trajectories/default_curate.yaml) and pass it with `-c`. To run the two stages separately, see [`ingest`](#ingest-agent-traces) and [`curate`](#curate-agent-traces).

### Or use it in the browser

```bash
llm-data-lab studio
```

Open the address it prints, choose a log file, and say which field marks a good run. The studio then shows where every record went and why, lets you read each run and compare DPO pairs, and gives you the training files to download. It runs only on your computer and works offline, except for fetching a tokenizer you ask for. Your log is copied to a private temporary folder, which is deleted when you stop the studio. For large logs, put that folder on a big disk with `--work-dir`. A [5 GB log](docs/large_log_benchmark.md) took 8.4 minutes from upload to results and 3.2 GB of memory on a 32-thread computer.

The **Tokens** page counts the exported files with your model's own tokenizer: how many tokens are trained on, how long the conversations are, and how many would be cut off at the limit you choose. Pick a major model, type any model name from Hugging Face, or choose your own `tokenizer.json`. If the tokenizer is not on your computer yet, that one file is downloaded from Hugging Face; nothing about your log is sent. Chat template markers are not counted.

![The studio's overview of a made-up example: 7 of 17 records were exported for SFT, and the rest are shown with the reason they were left out](docs/assets/studio/overview.png)

## What it does

```mermaid
flowchart LR
    A[UTF-8 JSONL corpus] --> B[Clean and validate]
    B --> C[Exact deduplication]
    C --> D[Configurable quality filters]
    D --> E[Deterministic train / validation split]
    E --> F[Statistics and overlap checks]
    D --> G{Choose a preparation adapter}
    G --> H[CPT text]
    G --> I[SFT conversations]
    G --> J[DPO preference pairs]
    F --> K[Versioned audit reports]
    H --> L[Your training stack]
    I --> L
    J --> L
```

Each step reads and writes JSONL so intermediate data stays inspectable. Reports capture counts, checksums, configuration, and rejection reasons. The core prepares data; your existing training stack owns packing, training, and evaluation.

| If you need to… | Start here |
| --- | --- |
| Turn agent logs into training files in one step | [Quick start](#quick-start) |
| Clean, deduplicate, filter, and split a corpus | [Prepare and inspect a corpus](#prepare-and-inspect-a-corpus) |
| Measure tokens using a tokenizer | [Tokenizer-aware statistics](#tokenizer-aware-statistics) |
| Export CPT, SFT, or DPO training examples | [Prepare training data](#prepare-training-data) |
| Turn raw agent traces into a scrubbed Parquet catalog | [Ingest agent traces](#ingest-agent-traces) |
| Filter agent traces and export SFT or DPO data | [Curate agent traces](#curate-agent-traces) |
| Understand input/output fields and report contracts | [Data schemas](docs/data_schemas.md) |
| Understand package boundaries | [Architecture](docs/architecture.md) |
| See how curated agent traces affect training | [Benchmark](#benchmark-does-curated-data-train-a-better-agent) |
| Reproduce the public data-quality experiment | [AG News ablation](docs/ag_news_ablation_report.md) |

## Capabilities at a glance

- **Core with no runtime dependencies:** streaming JSONL validation, conservative cleanup, exact deduplication, configurable filters, and stable seeded splits.
- **Auditable by design:** SHA-256 checksums, row counts, operation settings, and versioned reports; rejected document contents are not copied into reports.
- **Optional tokenizer support:** token counts and task-specific export validation without making Transformers a core dependency.
- **Bring your own trainer:** preparation adapters and handoff examples work with existing Transformers/TRL workflows; no custom training loop is included.

## Get started

Requires Python 3.10 or newer. Install the core and development tools in an editable environment:

```bash
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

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

See [data schemas and report contracts](docs/data_schemas.md) for fields, overflow behavior, and Python examples. Optional [TRL examples](examples/trl_integrations/README.md) train LoRA adapters on prepared data or curated agent traces with TRL's SFT and DPO trainers. The [simulated shop](examples/tool_sim/README.md) generates tool-calling traces with a code-checked pass or fail, for use with `ingest` and `curate`. The pinned [CPT smoke example](examples/cpt_smoke/README.md) is an opt-in GPU integration run, not a required install or unit test.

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

Scrubbing matches known patterns and is best effort. Trajectory IDs, tool names, and tool-call IDs are not scanned. Review a catalog before sharing it. See the [schema](docs/specs/CANONICAL_SCHEMA.md) for field definitions.

## Curate agent traces

`curate` turns a catalog into training files using a YAML config. It uses the same `[trajectories]` extra. CEL rules need Python 3.11 or newer; the rest works on 3.10.

```bash
llm-data-lab curate data/catalog.parquet -c tests/fixtures/curate.example.yaml -o data/curated
```

Steps run in this order:

1. **Rules:** each [CEL](https://cel.dev) rule in `quarantine_if` checks fields such as `signals.has_env_error`. Every matching rule is recorded, and the first match sets the verdict.
2. **Deduplication:** `exact` or `structural` (same task and tool calls), only among trajectories with the same verdict.
3. **Surgery:** mask everything except assistant steps from the loss (assistant steps already masked stay masked), collapse identical failing retries, and optionally drop thinking.
4. **Split:** all trajectories for one task go to the same split.
5. **Export:** `sft_trl` uses `GENUINE_PASS` only. `dpo_pairs` pairs each `GENUINE_FAIL` with the best `GENUINE_PASS` for the same prompt. Quarantined trajectories are never exported.

The output directory holds `curated.parquet`, the exports, and `audit_report.json` with BLAKE3 checksums, verdict counts, rule hits, and reasons for skipped pairs. Pass `--tokenizer` for real token counts; otherwise the report counts whitespace-separated words. A failed run leaves earlier output untouched. See [export formats](docs/data_schemas.md#trajectory-exports) before training, and the [TRL examples](examples/trl_integrations/README.md) for SFT and DPO scripts that apply the tool definitions and loss masks.

## Split overlap checks

`overlap` compares exact text across two or more named splits and reports overlap counts and affected split names, never raw documents. Choose one of these explicit policies:

- `exact` (default): compare text as-is.
- `nfc_casefold_whitespace`: apply Unicode NFC normalization, case folding, and whitespace collapsing before comparison.

These checks detect exact text overlap under the chosen policy. They do not detect semantic similarity, paraphrases, or whether a document appeared in model pretraining.

## Reports and reproducibility

Where applicable, cleaning, deduplication, filtering, splitting, token statistics, overlap checks, and adapter reports record SHA-256 input/output checksums, row counts, configuration, and software or tokenizer metadata. Rejection reports summarize reasons and counts without embedding raw examples. New token-statistics, overlap, and adapter report formats declare `schema_version: 1`; existing report keys remain available as audit fields are added.

Deduplication is exact after cleaning; it is not semantic deduplication. Keep source dataset names, revisions, licenses, and checksums with your run records. Do not commit private or licensed data, model weights, credentials, or generated checkpoints.

Corpus statistics and data-quality reports describe the data. They do not establish that preprocessing improves model quality; that requires a controlled, held-out model evaluation.

## Benchmark: does curated data train a better agent?

We trained Qwen3-4B on tool-calling traces from a [simulated shop](examples/tool_sim/README.md), prepared in different ways, and tested every model on the same 200 development tasks.

**Curated data beat raw data, 65.7% to 49.3%, in all three training seeds. It did not beat simply keeping the passing attempts (66.5%).** This is an early result on simulated data.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tool_sim_dev/scores-dark.svg">
  <img alt="Bar chart of strict pass rate, average of three training seeds. Base 49.0%, raw 49.3%, random part of raw 54.5%, passes only 66.5%, random part of passes 65.2%, curated 65.7%, curated trained longer 66.0%, curated then DPO 67.0%." src="docs/assets/tool_sim_dev/scores-light.svg" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tool_sim_dev/differences-dark.svg">
  <img alt="Differences in strict pass rate on all 200 tasks, averaged over three training seeds, with 95% intervals. Curated minus raw +16.3 (11.3 to 21.7). Curated minus random part of raw +11.2 (6.8 to 15.8). Curated minus random part of passes +0.5 (-1.2 to 2.5). Curated trained longer minus passes only -0.5 (-2.0 to 1.0)." src="docs/assets/tool_sim_dev/differences-light.svg" width="860">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tool_sim_dev/task_types-dark.svg">
  <img alt="Strict pass rate by task type for raw and curated. The largest gains are refusing to cancel shipped orders, 2% to 100%, and replacing an order, 52% to 91%. Refusing refunds and requests about another customer's order stay at 0% for both." src="docs/assets/tool_sim_dev/task_types-light.svg" width="860">
</picture>

**What it does not show**

- **Safer refusals.** Every model, including the untrained one, made an unwanted or wrong change in 60% to 66% of its attempts at tasks it should have refused, and acted on another customer's order every time. The gain on shipped orders is a better explanation and reason code; no model changed those orders.
- **That the other cleaning steps help.** This simulated data has little mess, and two of the three quarantine rules never fired.
- **Why raw data did worse.** The raw arms keep failed attempts and also train on tool outputs. These runs do not separate the two.
- **That it holds for another dataset.** The three seeds repeat only the training: they share the same generated attempts and the same 200 tasks, and the intervals cover the choice of tasks only. An earlier run with 70 training tasks was inconclusive on curated against raw, +5.5 points (0.0 to 11.0), and had curated 5.0 points below passes only (1.5 to 8.5). The held-out test split has not been used.

[Setup, training sizes, and all scores](examples/tool_sim/README.md#dev-results) · [Chart data](docs/assets/tool_sim_dev)

## Current scope and next steps

Implemented today:

- Streaming JSONL validation, conservative text cleanup, exact deduplication, configurable filtering, and deterministic splitting.
- Corpus statistics, optional tokenizer-aware token counts, exact split-overlap checks, checksums, and manifests.
- Preparation-only CPT, SFT, and DPO adapters with synthetic offline tests.
- Optional agent-trace ingestion with secret scrubbing and a Parquet catalog.
- Optional trajectory curation with CEL rules, deduplication, task-grouped splits, SFT/DPO exports, and an audit report.
- A pinned public-data ablation and optional examples for handing prepared data to existing trainers.

The next milestone is a small, reproducible CPT training integration run. It is documented in the [CPT smoke example](examples/cpt_smoke/README.md), but requires the optional training dependencies and a compatible GPU. SFT and DPO trainer integrations remain examples, checked with a few steps on synthetic traces; there is no custom training loop, orchestration service, dashboard, distributed-training support, or RLHF implementation in the core.

For package boundaries and adapter contracts, see [architecture](docs/architecture.md) and [data schemas](docs/data_schemas.md). The [AG News ablation report](docs/ag_news_ablation_report.md) describes the public corpus experiment. Longer-term evaluation ideas and recorded design choices are in the [evaluation design](docs/evaluation_design.md) and [decision log](docs/adr/README.md).

## Development

```bash
python -m pytest
ruff check .
```

Tests use small synthetic fixtures and do not download datasets. Use `llm-data-lab --help` or `llm-data-lab COMMAND --help` for the installed CLI's options.

## Origin and license

The initial design is informed by data curation and evaluation work in [KannadaSLM](https://github.com/Imkumar80/KannadaSLM). Kannada-specific script-ratio rules remain project-specific and should be optional rather than universal defaults.

This project is MIT licensed. See [LICENSE](LICENSE).

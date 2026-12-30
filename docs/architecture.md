# Data preparation architecture

The maintained package is intentionally small. `pipeline.py` owns streaming JSONL validation, cleaning, exact deduplication, filtering, deterministic splitting, corpus statistics, checksums, and run manifests. `token_stats.py` adds tokenizer-aware corpus diagnostics without importing Transformers unless the caller asks to load a tokenizer by name. `leakage.py` compares exact text across named splits and does not return document contents. `adapters/cpt.py`, `adapters/sft.py`, and `adapters/dpo.py` validate and export task-specific data but do not own training. `cli.py` exposes the same operations. GPU training and TRL integrations live only in examples.

## Optional trajectory ingestion and curation

`trajectories/` converts agent traces to a canonical Parquet catalog and is installed with `llm-data-lab[trajectories]`. The CLI imports it only when `ingest` or `curate` runs, so the core keeps zero runtime dependencies. An adapter in `trajectories/adapters/` maps source fields; `ingest.py` then scrubs the text, computes hashes and signals, and writes the catalog, in that order, so hashes never derive from a redacted secret. `schema.py` guarantees that `PENDING`, `VOID`, `INFRA`, and `STALE` trajectories have no reward. Errors name the record without quoting it, and a failed run leaves any existing output untouched. See [ADR 0004](adr/0004-agent-trajectory-schema-and-verdicts.md) and the [canonical schema](specs/CANONICAL_SCHEMA.md).

`curate.py` runs the second stage: `cel_engine.py` validates the config and applies quarantine rules, `dedup.py` removes duplicates within a verdict, `surgery.py` edits steps and refreshes signals, `leakage.split_by_group` keeps each task in one split, and `exporters.py` builds SFT and DPO rows. `manifest.py` then re-reads the written files to check row counts, verdicts, and split overlap. Outputs are built in a temporary sibling directory and moved into place only after those checks pass. The catalog is read twice, and only a summary of each record is held in memory: `plan.py` makes every pairing and export decision from those summaries. `parallel.py` spreads both stages over several processes for large files. `outcomes.py` turns the decisions into one outcome per record, which the `studio` package shows in the browser (see [ADR 0005](adr/0005-studio-on-the-standard-library.md)). The CEL library requires Python 3.11, so it is imported only when a config contains rules.

## Optional tokenizer support

The mandatory package has no runtime dependencies. Install `llm-data-lab[transformers]` only when using the CLI's `stats --tokenizer NAME_OR_PATH` form. Python callers may pass a tokenizer object directly and avoid Transformers entirely. Token counts omit special tokens by default. Empty or whitespace-only records count as zero and are not passed to the tokenizer. A tokenizer exception is raised as a record-numbered `RuntimeError`; malformed text fields are rejected with a `TypeError`.

`token_stats` returns a versioned report with the input file checksum when given a path, tokenizer identifier/revision where available, document and empty-document counts, total tokens, min/max/mean, p50/p90/p95 and an exact token-length histogram. Token-length aggregation stores counts by distinct length rather than one token count per document.

## Split overlap contract

`check_split_overlap` accepts a mapping of split names to JSONL paths or iterables of records. It reports documents per split, affected split names, pairwise unique overlapping texts and overlapping record counts. It uses SHA-256 fingerprints internally and never includes document text or per-document hashes in reports; path inputs include file-level SHA-256 checksums for audit.

Normalization policies are stable API values:

- `exact` compares decoded text as supplied.
- `nfc_casefold_whitespace` applies Unicode NFC, Unicode case folding, and collapses whitespace runs before comparison.

These checks find exact overlap under the selected normalization only. They are not semantic deduplication and cannot determine whether training data appeared in model pretraining.

## Audit report fields

Existing operation report keys remain available. Core processing reports add input/output SHA-256 values, row counts, operation configuration and software metadata. Filters include retained/rejected counts and a stable `rejected_by_reason` mapping. Split reports include input and both output checksums. Manifests retain their existing top-level structure and now record the input row count alongside its checksum.

New tokenizer and overlap report objects include `schema_version: 1`. Token length histogram keys are decimal strings to remain valid JSON object keys. Tokenizer reports for iterable inputs use a null input checksum because no canonical serialized file is available. Reports contain aggregate values, file-level checksums and configuration, not raw corpus text. Overlap keeps one fixed-size fingerprint per unique document in memory, so memory use still grows with the number of unique records.

## Validation and scope

The unit tests are offline and use tiny synthetic records and fake tokenizers. A user must explicitly opt in to tokenizer resolution, dataset downloads, or example training. The adapter APIs do not train or evaluate a model, and data diagnostics must not be presented as model-quality evidence. See [data schemas](data_schemas.md) for the task-specific input/output contracts.

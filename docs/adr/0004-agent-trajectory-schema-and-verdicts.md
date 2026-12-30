# ADR-0004: Canonical Agent Trajectory Schema, 6-State Verdicts, and Local Studio Boundary

- **Status:** Accepted; point 4 (the studio) superseded by [ADR 0005](0005-studio-on-the-standard-library.md)
- **Date:** 2026-12-04
- **Relates to:** ADR-0002 (Keep model runtimes out of the data core)

## Context
`llm-data-lab` currently focuses on text/document and single-turn instruction datasets (CPT, SFT, DPO) with streaming JSONL cleaning, exact deduplication, leakage checks, and tokenizer-aware statistics.

Multi-turn AI agent logs (from OpenAI/Anthropic tool-calling APIs, LangGraph, Browser-Use, OpenHands, and RL execution control planes such as Nacra) introduce failure modes that flat text cleaners cannot handle:
1. Heterogeneous log schemas across frameworks.
2. Infrastructure faults (HTTP 429/5xx, CAPTCHAs, sandbox timeouts) mixed with genuine model reasoning failures.
3. Leaked credentials/PII embedded inside tool observations (raw, URL-encoded, or base64-encoded).
4. Near-duplicate rollouts of the same prompt that differ only in timestamps or noisy observations.
5. Train/validation leakage when multiple rollouts of the same task split across train and val.
6. Observation token pollution during SFT when tool outputs are not masked out of the loss.

## Decision
1. **Introduce a Canonical Trajectory Schema (`src/llm_data_lab/trajectories/schema.py`):**
   - All ingress adapters normalize external logs into a unified Pydantic v2 `Trajectory` model stored locally as Parquet.
   - Compute deterministic BLAKE3 hashes for `task_hash` (normalized initial user prompt) and `action_skeleton_hash` (`task_hash` + ordered tool calls, covering both names and canonical JSON arguments).
   - Structural deduplication: Only trajectories with the same verdict may be compared. Comparing across verdicts would let `shortest_passing` delete the `GENUINE_FAIL` runs needed for DPO pairs.
2. **Adopt a Strict 6-State Verdict Taxonomy:**
   - Trainable evidence: `GENUINE_PASS`, `GENUINE_FAIL` (may carry real-valued `reward`).
   - Quarantined / Non-trainable: `PENDING`, `VOID`, `INFRA`, `STALE`.
   - **Hard Invariant:** Quarantined states MUST enforce `reward = None` (never `0.0`) and MUST be excluded from SFT/DPO exports unless explicitly overridden by a human ratification record.
3. **Use CEL for Declarative Curation Rules:**
   - Use `common-expression-language` (PyO3 Rust CEL bindings) to evaluate user-authored rules in `curate.yaml` deterministically, safely, and without arbitrary Python execution.
4. **Keep Local Studio Optional and Serverless:**
   - Add `src/llm_data_lab/studio/` behind `[project.optional-dependencies] studio = ["fastapi", "uvicorn", "duckdb", "python-multipart"]`.
   - Bundle compiled static frontend assets into `src/llm_data_lab/studio/static/` so `llm-data-lab studio` runs locally with zero external databases (no Postgres, no Docker).
   - Human verdict/loss-mask overrides write to an append-only `overrides.jsonl` patch log; source Parquet files remain immutable.

## Consequences
- **Positive:** Core `llm-data-lab` stays lightweight and runtime-free (honoring ADR-0002); teams can curate sensitive production logs 100% locally; Nacra Parquet catalogs plug in cleanly as an upstream source.
- **Trade-offs:** Adds an optional `[trajectories]` extra (`pydantic`, `blake3`, `pyarrow`; plus PyYAML and a CEL engine for curation; the CEL library needs Python 3.11 or newer). The core keeps zero runtime dependencies; requires maintaining a lightweight Vite/React build step for `studio/static/`.

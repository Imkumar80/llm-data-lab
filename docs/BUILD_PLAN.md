# Master Build Plan: `llm-data-lab` Trajectory Refinery

> **Status:** this is a plan, not a description of current behavior. Phases 1 (with the OpenAI/Anthropic adapter only) and 2 are implemented; later phases are not.

## Vision & Scope
Build the open-source, local-first **Trajectory Refinery** sitting between raw agent execution logs (production logs, LangGraph, Browser-Use, OpenAI/Anthropic JSONL, or Nacra Parquet catalogs) and post-training stacks (`TRL`, `Unsloth`, `Axolotl`, `verl`, `OpenRLHF`).

---

## Target Repository Layout
```text
llm-data-lab/
├── pyproject.toml
├── docs/
│   ├── adr/0004-agent-trajectory-schema-and-verdicts.md
│   ├── trajectory_ablation_report.md
│   └── specs/
├── src/llm_data_lab/
│   ├── cli.py                       # Add: ingest, curate, studio subcommands
│   ├── leakage.py                   # Extend: task_hash-grouped splitting
│   ├── token_stats.py               # Extend: assistant vs. tool token breakdown
│   ├── adapters/
│   │   ├── sft.py                   # Extend: conversational messages + tools + loss_mask
│   │   └── dpo.py                   # Extend: task_hash GENUINE_PASS vs GENUINE_FAIL mining
│   ├── trajectories/
│   │   ├── __init__.py
│   │   ├── schema.py                # Pydantic v2 models, 6-state Verdict, BLAKE3 hashes
│   │   ├── scrubber.py              # Multi-encoding secret/PII scrubber (raw/b64/url)
│   │   ├── cel_engine.py            # Rust-backed CEL rule evaluator
│   │   ├── dedup.py                 # Exact + action_skeleton_hash structural dedup
│   │   ├── surgery.py               # Step-level loss masking & retry-loop trimming
│   │   ├── manifest.py              # BLAKE3 checksums + reproducible audit report
│   │   └── adapters/
│   │       ├── __init__.py
│   │       ├── base.py              # IngressAdapter Protocol
│   │       ├── openai_jsonl.py      # OpenAI / Anthropic tool-call JSONL
│   │       ├── nacra_parquet.py     # Nacra Parquet/DuckDB rollout catalog reader
│   │       └── generic_trace.py     # LangGraph / Browser-Use / custom trace mapper
│   └── studio/
│       ├── __init__.py
│       ├── catalog.py               # DuckDB query layer over Parquet + overrides.jsonl
│       ├── server.py                # FastAPI REST API + static SPA hosting
│       ├── demo_data.py             # Bundled 25-trace demo generator (`--demo`)
│       └── static/                  # Compiled Vite + React + Tailwind bundle
├── frontend/                        # Vite + React + Tailwind source (dev only)
├── examples/trajectory_ablation/    # Pinned before/after ablation experiment
└── tests/
    ├── test_trajectories_schema.py
    ├── test_trajectories_scrubber.py
    ├── test_trajectories_ingest.py
    ├── test_trajectories_curate.py
    ├── test_trajectories_exports.py
    └── test_studio_api.py
```

---

## Dependencies (`pyproject.toml`)
The core keeps zero runtime dependencies. Everything here is an optional extra:
- **`[trajectories]` extra (Phase 1):** `pydantic>=2.7`, `blake3>=0.4`, `pyarrow>=16.0`
- **Added to `[trajectories]` in Phase 2:** `pyyaml>=6.0`, `common-expression-language>=0.1` (import as `cel`; requires Python 3.11 or newer, so rules are unavailable on 3.10)
- **Optional `[studio]` extra (Phase 4):** `fastapi>=0.115`, `uvicorn>=0.30`, `duckdb>=1.1`, `python-multipart>=0.0.9`

---

## Phase 1 (Week 1): ADR, Canonical Schema, Ingress & Secret Scrubber
**Objective:** Ingest raw agent traces from multiple sources into a clean, scrubbed, canonical Parquet catalog via CLI.

### Deliverables
1. `docs/adr/0004-agent-trajectory-schema-and-verdicts.md` committed.
2. `trajectories/schema.py` implementing `Verdict`, `ToolCall`, `Step`, `TrajectorySignals`, `Trajectory` with:
   - Pydantic validator forcing `reward = None` for `PENDING | VOID | INFRA | STALE`.
   - Deterministic BLAKE3 `task_hash` and `action_skeleton_hash` (tool names and canonical JSON arguments).
   - Deterministic signal computation: `schema_valid`, `tool_compliant` (checks `tool_calls` against `declared_tools` and verifies every `tool_call.id` has a matching `tool` observation), `has_env_error` (HTTP 429/5xx, CAPTCHA, timeout regexes), `has_recovery`, `turn_count` (number of non-system steps).
3. `trajectories/scrubber.py`:
   - Scans all step `content`, `thinking`, and `tool_calls.arguments` across **raw**, **URL-decoded**, and **base64-decoded** views.
   - Detects OpenAI/Anthropic/AWS/GitHub/Bearer/JWT/generic secret patterns and emails/phones.
   - Supports `action="redact"` (replaces with `[REDACTED:<TYPE>]`) and `action="quarantine"` (sets `signals.has_secret_leak = True` and verdict `VOID`).
4. Ingress adapters:
   - `openai_jsonl.py` (OpenAI `messages` + `tool_calls` + optional `tools`; Anthropic `tool_use`/`tool_result` blocks).
   - *Deferred until real sample files exist:* `nacra_parquet.py` (reads Nacra Parquet/DuckDB rollout tables, mapping Nacra's 6-state verdicts 1:1).
   - *Deferred until real sample files exist:* `generic_trace.py` (configurable field mapping for LangGraph / Browser-Use / custom JSONL).
5. CLI command:
   ```bash
   llm-data-lab ingest <input_path> --adapter openai_jsonl -o <catalog.parquet> [--scrub redact|quarantine|off]
   ```

### Acceptance Criteria
- All 5 fixtures in `configs/sample_traces.jsonl` ingest cleanly with expected signals and secret redactions. Ingest keeps source verdicts; only secret quarantine changes them.
- `pytest -q` passes 100%.

---

## Phase 2 (Week 2): CEL Engine, Dedup, Step Surgery & Training Exports
**Objective:** Filter, deduplicate, apply step-level surgery, split without leakage, and export TRL-ready SFT & DPO datasets with an audit manifest.

### Deliverables
1. `trajectories/cel_engine.py`:
   - Compiles CEL rules once via `cel.compile(expr)` and evaluates against serialized trajectory dicts.
   - Evaluates `quarantine_if` rules in order, recording every matched rule name in `rejection_reasons` and updating `verdict` (and forcing `reward = None` when quarantined).
2. `trajectories/dedup.py`:
   - `mode="exact"`: BLAKE3 hash of canonicalized steps.
   - `mode="structural"`: groups by `signals.action_skeleton_hash` and keeps winner via `shortest_passing`, `highest_reward`, or `first`.
   - Only trajectories with the same verdict may be compared. Comparing across verdicts would let `shortest_passing` delete the `GENUINE_FAIL` runs needed for DPO pairs.
3. `trajectories/surgery.py`:
   - `mask_tool_observations=True`: sets `loss_mask = 0` on `role == "tool"` (and `role in {"system", "user"}`).
   - `trim_identical_retries=True`: collapses consecutive identical failing tool calls while optionally preserving the final recovery step.
   - `strip_thinking=False`: optionally removes `thinking` blocks before export.
4. Core module extensions:
   - `leakage.py`: add `split_by_group(records, group_key="task_hash", val_ratio=0.1, seed=42)` so rollouts of the same task never span train and validation.
   - `adapters/sft.py`: export TRL conversational format (`{"messages": [...], "tools": [...]}`) compatible with `SFTConfig(assistant_only_loss=True)`, plus an optional `prompt`/`completion` step-unrolled format with explicit `loss_mask`.
   - `adapters/dpo.py`: group by `task_hash`, pair `GENUINE_PASS` (chosen) vs. `GENUINE_FAIL` (rejected) — or shortest passing vs. bloated passing when configured — outputting TRL `DPOTrainer` format (`{"prompt": ..., "chosen": ..., "rejected": ...}`).
5. `trajectories/manifest.py`: writes `audit_report.json` with input/output BLAKE3 checksums, verdict distribution before/after, rule hit counts, dedup drop count, and token stats (assistant tokens vs. masked tool tokens).
6. CLI command:
   ```bash
   llm-data-lab curate <catalog.parquet> -c curate.yaml -o <out_dir>
   ```

### Acceptance Criteria
- Zero `INFRA`, `VOID`, `STALE`, or `PENDING` trajectories appear in SFT or DPO exports.
- Zero `task_hash` overlap between exported train and val splits.
- `audit_report.json` matches exact exported row counts and BLAKE3 checksums.

---

## Phase 3 (Week 3): Pinned Agent Trajectory Ablation & Release
**Objective:** Prove downstream model improvement on a reproducible public dataset and ship v0.2 / PyPI release.

### Deliverables
1. `examples/trajectory_ablation/` script following the pattern of `examples/data_quality_ablation/`.
2. `docs/trajectory_ablation_report.md` documenting Baseline Raw SFT vs. Curated SFT vs. Curated SFT+DPO on a compact 4B–8B model (tool-call accuracy, pass@1, token reduction).
3. Updated root `README.md` with new positioning, quickstart, and results.

This runs before the Studio UI so the central claim is tested before investing in an interface.

---

## Phase 4 (Week 4): Local Trajectory Studio (`llm-data-lab studio`)
> **Superseded** by [ADR 0005](adr/0005-studio-on-the-standard-library.md).

**Objective:** Ship a single-command, Jellykit-inspired visual workspace backed by DuckDB + FastAPI + bundled React SPA.

### Deliverables
1. `studio/catalog.py`: DuckDB SQL query layer reading Parquet directly and overlaying append-only `overrides.jsonl` at read time (source Parquet is never mutated).
2. `studio/server.py`: FastAPI REST endpoints (`/api/stats`, `/api/trajectories`, `/api/trajectories/{id}`, `/api/preview-cel`, `/api/dpo-pairs`, `/api/override`, `/api/upload`, `/api/export`) + serves `studio/static/index.html`.
3. `frontend/` (Vite + React + TypeScript + Tailwind):
   - Drag-and-drop JSONL/Parquet ingestion bar.
   - Live CEL filter bar showing instant keep/quarantine delta counts.
   - Left pane: virtualized/paginated trajectory list with 6-state color-coded verdict badges and signal pills.
   - Right pane (`StepTimeline`): collapsible step cards, syntax-highlighted JSON tool arguments, truncated/expandable tool observations, rejection reason banner, and per-step `loss_mask` toggle + verdict ratification buttons.
   - `DpoDiffView`: side-by-side comparison of `GENUINE_PASS` vs. `GENUINE_FAIL` trajectories sharing a `task_hash`.
4. `studio/demo_data.py` + CLI command:
   ```bash
   llm-data-lab studio [catalog.parquet] [--demo] [--port 8080]
   ```

### Acceptance Criteria
- `llm-data-lab studio --demo` boots and opens a populated Trajectory Inspector in **< 15 seconds** with zero external dependencies.
- FastAPI API tests in `tests/test_studio_api.py` pass cleanly.

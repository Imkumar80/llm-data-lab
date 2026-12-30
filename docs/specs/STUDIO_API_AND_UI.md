# Local Trajectory Studio: API, DuckDB & UI Spec

> **Superseded** by [ADR 0005](../adr/0005-studio-on-the-standard-library.md). The studio was built without FastAPI, DuckDB, or React, and does not edit verdicts. This is kept as history.

## 1. Local-First Storage & Immutability
- **Primary Store:** Local Parquet file (`catalog.parquet`) queried directly via **DuckDB**.
- **Human Override Patch Log:** Stored beside the catalog as `<catalog_stem>.overrides.jsonl`.
  - Each line: `{"ts": "2026-12-04T15:00:00Z", "trajectory_id": "traj_001", "verdict": "GENUINE_PASS", "step_loss_masks": {"2": 0}, "note": "Verified recovery"}`.
  - At query time, `studio/catalog.py` applies the latest override per `trajectory_id` in memory / via a DuckDB view so the source Parquet file is **never mutated**.

## 2. FastAPI REST Endpoints (`src/llm_data_lab/studio/server.py`)
| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/stats` | Returns total count, 6-state verdict histogram, top tools, and signal failure counts. |
| `GET` | `/api/trajectories` | Paginated list (`limit`, `offset`, `verdict`, `tool`, `search`, `min_turns`, `max_turns`). Returns summary rows (no heavy step bodies). |
| `GET` | `/api/trajectories/{id}` | Full `Trajectory` JSON including all steps, signals, rejection reasons, and active human overrides. |
| `POST` | `/api/preview-cel` | Body: `{"cel": "signals.turn_count >= 3 && !signals.has_env_error"}`. Returns `{"matched": int, "unmatched": int, "sample_ids": [...]}` without mutating state. |
| `GET` | `/api/dpo-pairs` | Returns candidate `(chosen, rejected)` trajectory ID pairs grouped by `task_hash`. |
| `POST` | `/api/override` | Appends a human verdict or per-step `loss_mask` override to `overrides.jsonl`. |
| `POST` | `/api/upload` | Accepts dropped `.jsonl` or `.parquet` file + adapter name, ingests into a temp/workspace Parquet catalog, and switches active catalog. |
| `POST` | `/api/export` | Exports filtered + overridden catalog to SFT or DPO Parquet/JSONL + `audit_report.json` and returns download path/summary. |

## 3. Frontend Architecture (`frontend/`)
- **Stack:** Vite + React 18 + TypeScript + Tailwind CSS (minimal dependencies; no heavy component libraries required).
- **Layout (Jellykit-inspired zero-friction workspace):**
  1. **Top Bar:** Active catalog name, drag-and-drop "Load File" button, 6-state verdict summary pills, and "Export SFT / DPO" action button.
  2. **CEL Rule Bar (`CelRuleBar.tsx`):** Single-line input for live CEL expressions with instant syntax validation and matched/unmatched count badges.
  3. **Main Split View:**
     - **Left Pane (`TrajectoryList.tsx`):** Searchable, filterable list of trajectories with color-coded verdict badges (`GENUINE_PASS` green, `GENUINE_FAIL` amber, `INFRA` red, `VOID` slate, `PENDING` blue, `STALE` purple), turn count, and signal icons (secret scrubbed, env error, recovery).
     - **Right Pane — Tab 1 (`StepTimeline.tsx`):** Chronological collapsible step cards showing role badge, reasoning (`thinking`) drawer, syntax-highlighted `tool_calls` JSON, expandable `tool` observation box, per-step `loss_mask` toggle (`TRAIN` vs `MASKED`), rejection reasons banner, and Verdict Ratification buttons.
     - **Right Pane — Tab 2 (`DpoDiffView.tsx`):** Side-by-side view of a `GENUINE_PASS` trajectory and a `GENUINE_FAIL` trajectory for the same `task_hash`, highlighting where tool calls diverged.

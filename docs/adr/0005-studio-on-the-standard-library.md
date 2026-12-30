# 0005. Build the studio on Python's standard library

- **Status:** Accepted
- **Date:** 2026-12-30
- **Decision makers:** Kumar R Shet, with Claude Code
- **Supersedes:** Point 4 of [ADR 0004](0004-agent-trajectory-schema-and-verdicts.md), and the design in [STUDIO_API_AND_UI.md](../specs/STUDIO_API_AND_UI.md)

## Context

ADR 0004 planned a studio with FastAPI, DuckDB, and a compiled React page, with verdict and mask editing. Two things changed. The test on [real agent logs](../real_logs_report.md) showed that users first need to see what happened to every record and why. And a 5 GB log did not fit the in-memory curation step that the studio would have called.

## Decision

- `llm-data-lab studio` uses `http.server` and plain HTML, CSS, and JavaScript. It needs nothing beyond the `[trajectories]` extra, and there is no build step.
- Token counts use the `tokenizers` package, now part of that extra. When a person picks a model whose tokenizer is not on the computer, the studio downloads that model's `tokenizer.json` from Hugging Face with `huggingface_hub`. This is its only outside request, it carries no log content, and no code that comes with a model is run.
- The browser copies the chosen file to a private temporary folder. The studio listens on 127.0.0.1 only and deletes the folder when it stops.
- It runs the same `ingest_traces` and `curate_catalog` functions as `prepare`. `outcomes.py` turns their decisions into exactly one outcome per record; no rule is written twice.
- `curate_catalog` reads the catalog twice and keeps a summary of each record, not its text. Several processes share the work on large files.
- Version 1 does not change verdicts or masks.

## Consequences

- Anyone who can run `prepare` can run the studio, offline.
- Progress is polled, and lists are filtered in memory. Text search reads the stored text from disk, so it takes seconds on a multi-gigabyte log.
- One file is processed at a time, and nothing is kept between sessions.
- Agent logs can hold secrets and hostile text. Every request needs a cookie made at start and a local `Host` header, log text is only added with `textContent`, and a Content-Security-Policy blocks everything but the studio's own files.
- Editing verdicts, if it is added, should follow ADR 0004: an append-only side file, never the source.

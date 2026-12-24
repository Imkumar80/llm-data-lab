# Pinned Agent Trajectory Ablation Experiment

Follow the same scientific rigor as `docs/adr/0003-use-a-pinned-ag-news-slice-for-the-first-public-ablation.md` and `docs/ag_news_ablation_report.md`.

## Hypothesis
Training a compact 4B–8B open-weight model (e.g., Qwen3-4B or Qwen2.5-7B-Instruct) on **curated, scrubbed, structurally deduplicated, observation-loss-masked** agent trajectories (plus mined DPO pairs) achieves higher tool-call accuracy and task pass@1 using **fewer training tokens** than training on raw unfiltered agent logs.

## Experimental Arms
1. **Arm 0 — Base Model:** Zero-shot evaluation without fine-tuning.
2. **Arm 1 — Raw SFT (Control):** Fine-tune directly on raw unfiltered trajectories (includes `INFRA` errors, broken tool calls, duplicates, and unmasked tool observations).
3. **Arm 2 — Curated SFT (`llm-data-lab`):** Quarantine `INFRA`/`VOID` via CEL rules, structural dedup by `action_skeleton_hash`, `loss_mask = 0` on tool observations (`assistant_only_loss=True`), and `task_hash`-grouped train/val split.
4. **Arm 3 — Curated SFT + DPO (`llm-data-lab`):** Start from Arm 2 checkpoint and run 1 epoch of DPO on auto-mined `(GENUINE_PASS, GENUINE_FAIL)` pairs sharing `task_hash`.

## Reported Metrics (`docs/trajectory_ablation_report.md`)
- Dataset size before/after (trajectories & total trainable tokens).
- Tool-call JSON schema validity rate (%).
- Declared action-space compliance rate (%).
- Held-out task Pass@1 (verified zero `task_hash` overlap with train).
- Wall-clock training time and GPU memory (highlighting compute saved by dropping noise).

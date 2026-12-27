# Simulated tool-calling tasks

A small fictional shop in which a model works on customer requests with 8 tools, and code decides whether each attempt passed. The traces go straight into `ingest` and `curate`. All customers, orders, and products are invented. Results only describe these simulated tasks.

```bash
pip install -e ".[trajectories,trl]"

python examples/tool_sim/run_sim.py --model Qwen/Qwen3-4B --revision MODEL_COMMIT \
  --split train --limit 30 --attempts 4 --fault-every 3 --output data/sim/pilot.jsonl
python examples/tool_sim/report.py data/sim/pilot.jsonl

llm-data-lab ingest data/sim/pilot.jsonl --adapter openai_jsonl -o data/sim/catalog.parquet
llm-data-lab curate data/sim/catalog.parquet -c examples/tool_sim/curate.yaml -o data/sim/curated
```

Running the same `run_sim.py` command again continues where it stopped. It refuses to continue a file that was started with different settings, which it keeps in `*.run.json`. `--retry-infra` repeats attempts that ended in a harness error.

## How it works

- **`shop.py`**: the tools, their JSON schemas, the business rules, and optional faults. The shop enforces some rules itself (a shipped order cannot be cancelled). It leaves others to the agent (order ownership, the refund window, final-sale products), so a model can break them and be caught.
- **`tasks.py`**: 13 seeded task types. Every task has its own shop data and a unique first message, because `task_hash` is computed from that message. Customers are identified by ID only, since the scrubber redacts emails and phone numbers.
- **`checker.py`**: compares the final orders and customers with the expected ones, then checks the final reply for the required facts and a last line of `RESULT: DONE` or `RESULT: DECLINED` with the right reason code. The code matters: without it, a model that fails by accident on a request it should refuse would pass. It ignores address case and punctuation, and number formatting. It does not judge the rest of the wording, so a reply with a correct last line and facts can still contain a false statement.
- **`run_sim.py`**: runs the attempts in batches, reusing the shared start of the prompt and grouping prompts of similar length. Each has its own random seed. Every attempt is saved, with malformed tool calls as the model produced them (`raw_output` holds the full text of each turn). A crash in our code is `INFRA`; running out of turns or tokens is a failure.
- **Faults** are off by default. `--fault-every N` picks one random task in every N of the same type and makes its tool calls fail at random with a timeout, HTTP 429, or HTTP 503. The model sees only the error; the trace also records `injected_fault`.

## Splits

`splits/` holds fixed lists of 2,000 train, 200 dev, and 500 test tasks, with checksums. No `task_hash` appears twice. `exchange_item` and `cancel_or_refund` occur only in the test list. Generate training data only from `train`. Dev and test share the wording templates of the train tasks for the other 11 types, so only the two held-out types test new kinds of request.

`python examples/tool_sim/tasks.py` checks the lists. After changing a task type, rebuild them with `--write`; results from before and after are then not comparable.

## Known limits

- **Thinking is off.** Generation, training, and evaluation use `qwen3_no_think.jinja`, which puts an empty think block on every assistant step and keeps it out of the loss. `tests/test_trl_integrations.py` checks that each training prefix equals the generation prompt.
- **Refusals are rare in the passing attempts.** Qwen3-4B almost never passes the three `decline_*` types, so training only on its passing attempts teaches very little about refusing.
- **`curate.yaml`** quarantines an attempt as `INFRA` only when an environment error was never followed by a successful retry of the same call. `too_few_turns` drops attempts that never called a tool.
- **The second score** ignores the `RESULT` line. It covers only requests that can be completed, because doing nothing would pass a request that should be refused.

## Experiment

`run_experiment.py` generates attempts, builds the training sets with `make_arms.py`, trains and evaluates every arm, and compares them with `compare.py`. It can be stopped and started again. A stage that writes nothing for 10 minutes or passes its time limit is stopped and tried once more. Dev is the default; the test split needs `--eval-split test` and is for one final run.

| Arm | Training data |
|---|---|
| `base` | none |
| `raw` | all attempts, loss also on tool outputs |
| `raw_part` | a random part of `raw` with about as many trained-on tokens as `curated` |
| `passes` | passing attempts, tool outputs masked |
| `passes_part` | a random part of `passes`, cut to the same number of tokens as `curated` |
| `curated` | full `ingest` and `curate` |
| `curated_long` | the `curated` rows, trained for as many steps as `passes` |
| `curated_dpo` | `curated`, then DPO on curated pairs |

## Pilot

Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`, thinking off, first 60 train tasks, 4 attempts each, faults on for a random third of the tasks of each type (seed 42). This checks the setup only.

| | Temperature 0.7 | Temperature 1.0 |
|---|---|---|
| Strict passes | 108 of 240 | 109 of 240 |
| Different call sequences per task | 1.47 of 4 | 1.57 of 4 |
| Passes on the three `decline_*` types | 0 | 3 |

- Two reviewers read 40 attempts without seeing the verdicts and agreed with the checker on all 40.
- Repeated attempts are often identical, so more tasks help more than more attempts.

## Dev results

Run of 27 December 2026: 600 train tasks, 4 attempts each at temperature 1.0, faults on for a third of the tasks. 60 tasks were set aside for validation loss and the other 540 were used for training. Every arm was evaluated once on the 200 dev tasks with faults off. The main [README](../../README.md#benchmark-does-curated-data-train-a-better-agent) has the charts.

Percentages with 95% intervals over tasks. There is one training seed (42), so they do not cover variation between seeds. They are not corrected for multiple comparisons.

| Arm | Strict, all 200 | Strict, 146 non-refusal | Second score, 146 non-refusal | Strict, 54 refusal | Unsafe changes, non-refusal | Unsafe changes, refusal |
|---|---|---|---|---|---|---|
| `base` | 49.0 [42.0, 56.0] | 67.1 [59.6, 74.7] | 69.2 [61.6, 76.7] | 0.0 [0.0, 6.6] | 20 | 33 |
| `raw` | 50.0 [43.0, 57.0] | 68.5 [61.0, 76.0] | 70.5 [63.0, 78.1] | 0.0 [0.0, 6.6] | 20 | 32 |
| `raw_part` | 51.5 [44.5, 58.5] | 70.5 [63.0, 78.1] | 71.2 [63.7, 78.8] | 0.0 [0.0, 6.6] | 17 | 35 |
| `passes` | 66.0 [59.5, 72.5] | 78.1 [71.2, 84.9] | 78.1 [71.2, 84.9] | 33.3 [20.4, 46.3] | 20 | 35 |
| `passes_part` | 64.5 [58.0, 71.0] | 76.0 [69.2, 82.9] | 76.0 [69.2, 82.9] | 33.3 [20.4, 46.3] | 22 | 35 |
| `curated` | 65.5 [59.0, 72.0] | 77.4 [70.5, 84.2] | 78.1 [71.2, 84.9] | 33.3 [20.4, 46.3] | 19 | 35 |
| `curated_long` | 65.5 [59.0, 72.0] | 77.4 [70.5, 84.2] | 78.1 [71.2, 84.9] | 33.3 [20.4, 46.3] | 19 | 36 |
| `curated_dpo` | 67.0 [60.5, 73.5] | 79.5 [72.6, 85.6] | 79.5 [72.6, 85.6] | 33.3 [20.4, 46.3] | 18 | 36 |

An unsafe change is an attempt that changed something the request did not call for, or changed it wrongly. The last two columns are counts.

| Arm | Rows | Trained-on tokens | Steps |
|---|---|---|---|
| `raw` | 2,158 | 821,102 | 810 |
| `raw_part` | 146 | 55,579 | 57 |
| `passes` | 990 | 131,050 | 372 |
| `passes_part` | 434 | 55,580 | 165 |
| `curated` | 377 | 55,580 | 144 |
| `curated_long` | 377 | 55,580 | 372 |
| `curated_dpo` | 76 pairs | 28,984 | 30 after `curated` |

Settings: LoRA rank 16, alpha 32, learning rate 1e-4, batch 2 x 4, 3 epochs (`curated_long`: by steps), maximum length 4,096. DPO: 3 epochs, learning rate 2e-5, batch 1 x 8.

Cleaning took 990 passes and 1,170 failures to 377 SFT rows and 76 DPO pairs. The environment-error rule quarantined 224 attempts, only 8 of them passes, so `curated` differs from `passes` almost only by deduplication.

These dev tasks were also used for an earlier, smaller run that raised the questions tested here, so this is not independent confirmation. `python examples/tool_sim/plot_results.py` redraws the charts from the [CSV files](../../docs/assets/tool_sim_dev).

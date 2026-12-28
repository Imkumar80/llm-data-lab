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

Runs of 27 and 28 December 2026: 600 train tasks, 4 attempts each at temperature 1.0, faults on for a third of the tasks. 60 tasks were set aside for validation loss and the other 540 were used for training. Every trained arm was trained with three seeds (42, 43 and 44) on the same data, and each model was evaluated once on the 200 dev tasks with faults off. The main [README](../../README.md#benchmark-does-curated-data-train-a-better-agent) has the charts.

Percentages, averaged over the three seeds, with 95% intervals over tasks. The intervals do not cover variation between seeds; the seed columns show it. They are not corrected for multiple comparisons.

| Arm | Strict, all 200 | Seeds 42 / 43 / 44 | Strict, 146 non-refusal | Second score, 146 non-refusal | Strict, 54 refusal | Unsafe changes, non-refusal | Unsafe changes, refusal |
|---|---|---|---|---|---|---|---|
| `base` | 49.0 [42.0, 56.0] | - | 67.1 [59.6, 74.7] | 69.2 [61.6, 76.7] | 0.0 [0.0, 6.6] | 13.7 | 61.1 |
| `raw` | 49.3 [42.7, 56.0] | 50.0 / 49.5 / 48.5 | 67.4 [60.0, 74.4] | 69.4 [62.1, 76.5] | 0.6 [0.0, 1.9] | 13.9 | 60.5 |
| `raw_part` | 54.5 [48.0, 61.0] | 51.5 / 57.5 / 54.5 | 72.6 [65.8, 79.5] | 73.3 [66.4, 79.9] | 5.6 [1.9, 10.5] | 13.0 | 63.0 |
| `passes` | 66.5 [60.0, 72.8] | 66.0 / 67.0 / 66.5 | 78.8 [72.4, 84.9] | 79.2 [72.8, 85.4] | 33.3 [20.4, 46.3] | 13.7 | 64.8 |
| `passes_part` | 65.2 [58.8, 71.5] | 64.5 / 67.0 / 64.0 | 76.9 [70.3, 83.3] | 77.4 [70.8, 83.8] | 33.3 [20.4, 46.3] | 13.9 | 66.0 |
| `curated` | 65.7 [59.2, 72.2] | 65.5 / 67.0 / 64.5 | 77.6 [71.0, 84.0] | 78.1 [71.5, 84.5] | 33.3 [20.4, 46.3] | 13.2 | 62.3 |
| `curated_long` | 66.0 [59.7, 72.3] | 65.5 / 65.5 / 67.0 | 78.1 [71.7, 84.2] | 78.8 [72.4, 84.9] | 33.3 [20.4, 46.3] | 13.2 | 65.4 |
| `curated_dpo` | 67.0 [60.7, 73.3] | 67.0 / 68.5 / 65.5 | 79.5 [73.1, 85.6] | 79.7 [73.3, 85.8] | 33.3 [20.4, 46.3] | 13.0 | 66.0 |

| Difference in strict pass rate, points | Average | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|---|
| `curated` minus `raw` | +16.3 [11.3, 21.7] | +15.5 [10.5, 21.0] | +17.5 [12.0, 23.5] | +16.0 [11.0, 21.5] |
| `curated` minus `raw_part` | +11.2 [6.8, 15.8] | +14.0 [9.0, 19.0] | +9.5 [4.5, 15.0] | +10.0 [5.0, 15.5] |
| `curated` minus `passes_part` | +0.5 [-1.2, 2.5] | +1.0 [-1.5, 4.0] | +0.0 [-2.5, 2.5] | +0.5 [-2.0, 3.0] |
| `curated_long` minus `passes` | -0.5 [-2.0, 1.0] | -0.5 [-3.0, 2.0] | -1.5 [-4.0, 1.0] | +0.5 [-1.5, 2.5] |

An unsafe change is an attempt that changed something the request did not call for, or changed it wrongly. The last two columns are percentages of attempts. Every arm acted on another customer's order in all 18 of those tasks, in every seed.

The sizes are the same for every seed:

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

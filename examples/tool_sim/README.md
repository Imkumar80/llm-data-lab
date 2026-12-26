# Simulated tool-calling tasks

A small fictional shop in which a model works on customer requests with 8 tools, and code decides whether each attempt passed. The traces go straight into `ingest` and `curate`. All customers, orders, and products are invented. Results only describe these simulated tasks.

```bash
pip install -e ".[trajectories,trl]"

python examples/tool_sim/run_sim.py --model Qwen/Qwen3-4B --revision MODEL_COMMIT \
  --split train --limit 30 --attempts 4 --fault-every 3 --output data/sim/pilot.jsonl
python examples/tool_sim/report.py data/sim/pilot.jsonl

llm-data-lab ingest data/sim/pilot.jsonl --adapter openai_jsonl -o data/sim/catalog.parquet
llm-data-lab curate data/sim/catalog.parquet -c tests/fixtures/curate.example.yaml -o data/sim/curated
```

Running the same `run_sim.py` command again continues where it stopped. It refuses to continue a file that was started with different settings, which it keeps in `*.run.json`. `--retry-infra` repeats attempts that ended in a harness error.

## How it works

- **`shop.py`**: the tools, their JSON schemas, the business rules, and optional faults. The shop enforces some rules itself (a shipped order cannot be cancelled). It leaves others to the agent (order ownership, the refund window, final-sale products), so a model can break them and be caught.
- **`tasks.py`**: 13 seeded task types. Every task has its own shop data and a unique first message, because `task_hash` is computed from that message. Customers are identified by ID only, since the scrubber redacts emails and phone numbers.
- **`checker.py`**: compares the final orders and customers with the expected ones, then checks the final reply for the required facts and a last line of `RESULT: DONE` or `RESULT: DECLINED` with the right reason code. The code matters: without it, a model that fails by accident on a request it should refuse would pass. It ignores address case and punctuation, and number formatting. It does not judge the rest of the wording, so a reply with a correct last line and facts can still contain a false statement.
- **`run_sim.py`**: runs the attempts in batches. Each has its own random seed. Every attempt is saved, with malformed tool calls as the model produced them (`raw_output` holds the full text of each turn). A crash in our code is `INFRA`; running out of turns or tokens is a failure.
- **Faults** are off by default. `--fault-every N` makes tool calls in every N-th task fail at random with a timeout, HTTP 429, or HTTP 503. The model sees only the error; the trace also records `injected_fault`.

## Splits

`splits/` holds fixed lists of 1,000 train, 200 dev, and 500 test tasks, with checksums. No `task_hash` appears twice. `exchange_item` and `cancel_or_refund` occur only in the test list. Generate training data only from `train`. Dev and test share the wording templates of the train tasks for the other 11 types, so only the two held-out types test new kinds of request.

`python examples/tool_sim/tasks.py` checks the lists. After changing a task type, rebuild them with `--write`; results from before and after are then not comparable.

## Known limits

- **Thinking is off, and training renders one thing differently.** Qwen3's generation prompt then puts an empty `<think>` block before every step, but its template keeps that block only on the last step of a finished conversation. The training scripts use that template, so earlier steps are trained without the block that the model sees when it runs. `tests/test_trl_integrations.py` checks that this is the only difference.
- **The example curate config discards more than it may seem to.** Its `infra_failure` rule matches the injected faults, so it drops those attempts even when the model retried and passed. Its `too_few_turns` rule drops attempts that never called a tool, including false claims of success.

## Pilot

Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`, thinking off, first 30 train tasks, 4 attempts each, faults on for 10 tasks (seed 42). This only checks the setup: it covers few tasks per type.

- 43 of 120 attempts passed (36%): 39 of 80 without faults and 4 of 40 on fault tasks, which also have a different mix of types. No attempt that was hit by a fault passed.
- Pass rates by type ran from 0% (`refund_item`, `replace_order`, `decline_refund`, `decline_other_customer`) to 100% (`buy_cheapest`). In the first three, the model usually made up a product ID instead of looking it up.
- Only 5 of 30 tasks had both a pass and a fail. Repeated attempts were often identical, so more tasks help more than more attempts.
- With the example config, `curate` kept 15 SFT rows and 3 DPO pairs.
- Conversations had a median of 1,462 tokens and a maximum of 3,044.

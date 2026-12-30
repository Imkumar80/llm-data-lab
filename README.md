# LLM Data Lab

**Turn AI-agent logs into SFT and DPO training files, and see why each record was left out.**

[![Tests](https://github.com/Imkumar80/llm-data-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Imkumar80/llm-data-lab/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/kumar2235/qwen3-4b-tool-sim-lora)

LLM Data Lab reads the conversations your agent already logs and writes files you can train on. On the way it hides secrets it recognises, and leaves out broken runs and duplicates. It does not judge which good run is better. Your logs stay on your computer.

![The studio's overview of a made-up example: 7 of 17 records were exported for SFT, and the rest are shown with the reason they were left out](docs/assets/studio/overview.png)

## Install

You need Python 3.11 or newer, on Linux, Windows or macOS. In a terminal:

```bash
python -m venv ldl-env
source ldl-env/bin/activate        # Windows: ldl-env\Scripts\activate
python -m pip install "llm-data-lab[trajectories] @ https://github.com/Imkumar80/llm-data-lab/archive/refs/heads/main.zip"
```

On some systems the first command is `python3`. If PowerShell refuses to run `activate`, use Command Prompt. Windows on ARM is not supported yet, because one dependency has no ready-made package for it.

## Use it in the browser

```bash
llm-data-lab studio
```

Open the address it prints. Click **Try the made-up example**, or choose your own log file and say which field marks a good run. You can then:

- see where every record went, and why;
- read each run, opened at the message that caused the problem;
- compare the passing and the failing run of a DPO pair;
- count tokens with your model's own tokenizer, and see which conversations are too long for it;
- download the training files.

**Download your files before you stop the studio.** It works on a private copy of your log and deletes everything it made when it stops.

The studio runs only on your computer. Its one use of the internet is to fetch a tokenizer you pick from Hugging Face, and nothing about your log is sent. For large logs, choose a big disk with `--work-dir`.

## Use it in the terminal

```bash
llm-data-lab prepare logs.jsonl -o training_data
```

`logs.jsonl` holds one conversation per line, with a label saying whether the agent succeeded:

```json
{"messages": [{"role": "user", "content": "Weather in Goa?"}, {"role": "assistant", "content": "31C and sunny."}], "verdict": "pass"}
```

Include `tools` with your tool definitions if the agent calls any. The command prints what it kept, what it left out and why, then writes:

| File | Contents |
| --- | --- |
| `sft_trl.train.parquet`, `sft_trl.val.parquet` | Passing conversations, for SFT |
| `dpo_pairs.train.parquet`, `dpo_pairs.val.parquet` | A pass and a fail for the same task, for DPO |
| `curated.parquet` | Every conversation that was kept, with its verdict |
| `audit_report.json` | Counts, checksums and settings |

If your logs have no `verdict`:

| Your logs | Add |
| --- | --- |
| A field such as `resolved` holds true or false, or pass or fail | `--label-field resolved` |
| Each run has a numeric `reward` | `--pass-reward 1` |
| Every conversation is a good example | `--unlabelled pass` |

To change the rules, copy the [default settings](src/llm_data_lab/trajectories/default_curate.yaml) and pass your copy with `-c`.

## Which logs it reads

- OpenAI and Anthropic `messages`, with tool calls
- ShareGPT `conversations`
- A `trajectory` list, or JSON stored as text
- Harbor ATIF v1 files and job folders. Job folders have only been tested on made-up jobs.

The studio opens JSONL, JSON and Parquet files; Harbor job folders need the terminal. Plain question-and-answer datasets are not agent logs, and are refused with an explanation.

## How it has been tested

**Real logs.** On 1,242 records from eight public sources, all eight gave training rows, 720 for SFT in total. On three clean datasets with a success field, a ten-line script kept the same number of runs, so do not expect the tool to choose better ones. Nobody independent has reviewed these results yet. [Read the report](docs/real_logs_report.md).

**Large logs.** `prepare` took 6 minutes 38 seconds and 2.9 GB of memory on a 5 GB public log. That is one run, on a shared 32-thread computer, and nothing larger was tried. [Read the benchmark](docs/large_log_benchmark.md).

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

### Trained model

The adapters from this benchmark are on Hugging Face: **[kumar2235/qwen3-4b-tool-sim-lora](https://huggingface.co/kumar2235/qwen3-4b-tool-sim-lora)**. The page has the code to load them, the scores, and the same ten tasks answered by every version.

| | |
| --- | --- |
| Base model | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| Main adapter | LoRA trained on the curated data, 377 conversations |
| Also there | The six other trained versions, in `arms/`, so you can check the comparison |
| Training seed | 42. Its curated adapter scored 65.5%; the 65.7% above is the average of three seeds. |
| License | Apache-2.0 |

**It is a research result, not an assistant to deploy.** In testing it acted on another customer's order in all 18 tasks where it should have refused. Enforce such rules in your own code.

## Limits

- It finds secrets by known patterns and can miss some. Check the files before you share them.
- Verdicts come from your logs. If a label is wrong, the training row will be too.
- The studio cannot change a verdict yet.
- It prepares data. Training stays in Transformers, TRL or another library; see the [TRL examples](examples/trl_integrations/README.md).

Next is wider support for runs from RL environments: testing real Harbor jobs, then a reader for Nacra rollouts.

## Plain-text data

The package also cleans, deduplicates, filters, splits and checks plain-text JSONL. These commands need no extra packages. The [command guide](docs/guide.md) covers them, and the [AG News report](docs/ag_news_ablation_report.md) shows them on a public dataset.

## Documentation

| | |
| --- | --- |
| [Command guide](docs/guide.md) | Every command, with examples |
| [Data schemas](docs/data_schemas.md) | Fields of each input, output and report |
| [Architecture](docs/architecture.md) and [decisions](docs/adr/README.md) | How it is built, and why |
| [Simulated shop](examples/tool_sim/README.md) | The benchmark's setup and all its scores |

## Help and contributions

Feedback, bug reports and code are welcome. [Open an issue](https://github.com/Imkumar80/llm-data-lab/issues) if a log does not load or a check gets something wrong. Please send a small made-up example, never a private log.

### Development

```bash
git clone https://github.com/Imkumar80/llm-data-lab.git
cd llm-data-lab
python -m venv .venv
source .venv/bin/activate               # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,trajectories]"
python -m pytest
ruff check .
```

Tests use small made-up data and download nothing. To check an installed copy from start to finish, run `tests/smoke_studio.py` outside the repository.

## Origin and license

Made by Kumar R Shet. The project grew from data work in [KannadaSLM](https://github.com/Imkumar80/KannadaSLM). MIT licensed; see [LICENSE](LICENSE).

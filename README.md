<p align="center">
  <img src="docs/assets/readme/hero.gif" alt="LLM Data Lab. 1,242 real agent records sort themselves by what happened to them: 720 became SFT rows, 460 were failed runs, and 62 were broken or unusable." width="880">
</p>

<p align="center">
  <a href="https://github.com/Imkumar80/llm-data-lab/actions/workflows/tests.yml"><img src="https://github.com/Imkumar80/llm-data-lab/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-1414ff.svg" alt="Python 3.11 or newer">
  <img src="https://img.shields.io/badge/Linux%20%7C%20Windows%20%7C%20macOS-0a0a0a.svg" alt="Linux, Windows and macOS">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1414ff.svg" alt="License: MIT"></a>
  <a href="https://huggingface.co/kumar2235/qwen3-4b-tool-sim-lora"><img src="https://img.shields.io/badge/Hugging%20Face-model-dcff4f.svg?logo=huggingface&logoColor=black" alt="Model on Hugging Face"></a>
</p>

<p align="center">
  <strong>LLM Data Lab</strong> turns the conversations your AI agent already logs into SFT and DPO training files.<br>
  It checks them on the way, and tells you why each record was left out. Your logs stay on your computer.
</p>

```bash
uv tool install "llm-data-lab[trajectories] @ https://github.com/Imkumar80/llm-data-lab/archive/refs/heads/main.zip"
llm-data-lab studio
```

<p align="center">
  <a href="https://imkumar80.github.io/llm-data-lab/"><b>Website</b></a> &bull;
  <a href="#what-you-can-do">What you can do</a> &bull;
  <a href="#quickstart">Quickstart</a> &bull;
  <a href="docs/user_guide.md">User guide</a> &bull;
  <a href="#how-it-works">How it works</a> &bull;
  <a href="#tested-on-real-logs">Real logs</a> &bull;
  <a href="#benchmark-does-curated-data-train-a-better-agent">Benchmark</a> &bull;
  <a href="#trained-model">Model</a> &bull;
  <a href="#documentation">Docs</a> &bull;
  <a href="#contributing">Contributing</a>
</p>

---

## What you can do

<p align="center">
  <img src="docs/assets/video/llm-data-lab.gif" alt="A 42-second tour: 1,242 real records sorted by what happened to them, then the studio opening a log, showing where every record went, finding a broken run and checking token limits." width="720"><br>
  <a href="https://github.com/Imkumar80/llm-data-lab/raw/main/docs/assets/video/llm-data-lab.mp4">Download the sharper video</a>
</p>

These are recordings of the studio, with its made-up example.

<table>
  <tr>
    <td width="55%"><img src="docs/assets/studio/flow.gif" alt="A flow chart splits 17 made-up records into 7 exported for SFT, 3 failed runs, 3 with broken tool calls and 4 others." width="100%"></td>
    <td width="45%">
      <h3>See where every record went.</h3>
      Each record has exactly one outcome, and the numbers always add up to your file. Click a group to see the records in it.
    </td>
  </tr>
  <tr>
    <td width="55%"><img src="docs/assets/studio/run.gif" alt="The messages of a made-up run, with the faulty tool call marked in red." width="100%"></td>
    <td width="45%">
      <h3>Find the message that broke it.</h3>
      A run opens at the step that caused the problem: a tool that does not exist, arguments that are not valid JSON, or a call that never got an answer. Secrets it recognises are hidden.
    </td>
  </tr>
  <tr>
    <td width="55%"><img src="docs/assets/studio/pairs.gif" alt="A passing and a failing made-up run of the same task, side by side." width="100%"></td>
    <td width="45%">
      <h3>Compare a pass with a fail.</h3>
      A DPO pair is made only from two runs of the same task. Read both side by side before you train on them.
    </td>
  </tr>
  <tr>
    <td width="55%"><img src="docs/assets/studio/tokens.gif" alt="Token counts for the made-up example, with a chart of conversation lengths against a chosen limit." width="100%"></td>
    <td width="45%">
      <h3>Know what fits before you train.</h3>
      Count tokens with your model's own tokenizer. Pick from 12 major models, type any name from Hugging Face, or use your own file, and see how much would be cut off.
    </td>
  </tr>
</table>

## Quickstart

You need Python 3.11 or newer. No GPU, account or API key.

### 1. Install

With [uv](https://docs.astral.sh/uv/getting-started/installation/), use the command at the top of this page. With pip:

```bash
python -m venv ldl-env
source ldl-env/bin/activate        # Windows: ldl-env\Scripts\activate
python -m pip install "llm-data-lab[trajectories] @ https://github.com/Imkumar80/llm-data-lab/archive/refs/heads/main.zip"
```

On some systems the first command is `python3`. If PowerShell refuses to run `activate`, use Command Prompt. Windows on ARM is not supported yet, because one dependency has no ready-made package for it.

### 2. Open the studio

```bash
llm-data-lab studio
```

Open the address it prints, then click **Try the made-up example** or choose your own log. Say which field marks a good run, and the studio checks every record. The [user guide](docs/user_guide.md) explains each step with pictures.

> [!IMPORTANT]
> Download your files before you stop the studio. It works on a private copy of your log, and deletes everything it made when it stops.

### Or use one command

```bash
llm-data-lab prepare logs.jsonl -o training_data
```

`logs.jsonl` holds one conversation per line, with a label saying whether the agent succeeded. Include `tools` with your tool definitions if the agent calls any.

```json
{"messages": [{"role": "user", "content": "Weather in Goa?"}, {"role": "assistant", "content": "31C and sunny."}], "verdict": "pass"}
```

| It writes | Contents |
| --- | --- |
| `sft_trl.train.parquet`, `sft_trl.val.parquet` | Passing conversations, for SFT |
| `dpo_pairs.train.parquet`, `dpo_pairs.val.parquet` | A pass and a fail for the same task, for DPO |
| `curated.parquet` | Every conversation that was kept, with its verdict |
| `audit_report.json` | Counts, checksums and settings |

| If your logs have no `verdict` | Add |
| --- | --- |
| A field such as `resolved` holds true or false, or pass or fail | `--label-field resolved` |
| Each run has a numeric `reward` | `--pass-reward 1` |
| Every conversation is a good example | `--unlabelled pass` |

## How it works

```mermaid
flowchart LR
    A[Your agent logs] --> B[Read the format]
    B --> C[Hide secrets]
    C --> D[Check every run]
    D --> E[Split by task]
    E --> F[SFT rows]
    E --> G[DPO pairs]
    D --> H[Left out, with the reason]
```

- **It reads** OpenAI and Anthropic `messages` with tool calls, ShareGPT `conversations`, a `trajectory` list, JSON stored as text, and Harbor ATIF v1. The studio opens JSONL, JSON and Parquet files; Harbor job folders need the terminal, and have only been tested on made-up jobs.
- **It leaves out** broken tool calls, runs that ended on a server error, duplicates and runs without a label. A server error is never counted as the agent's mistake.
- **It splits by task,** so attempts at one task never land in both the training and the validation file.
- **You can change the rules.** Copy the [default settings](src/llm_data_lab/trajectories/default_curate.yaml) and pass your copy with `-c`.
- **It stays local.** The studio answers only to your own computer. Its one use of the internet is to fetch a tokenizer you pick, and nothing about your log is sent.

## Tested on real logs

| | Result | Details |
| --- | --- | --- |
| **Eight public sources** | 1,242 records, and all eight sources gave training rows: 720 for SFT | [Report](docs/real_logs_report.md) |
| **A 5 GB log** | 6 min 38 s and 2.9 GB of memory with `prepare`, on a shared 32-thread computer | [Benchmark](docs/large_log_benchmark.md) |

The 5 GB time is from one run, and nothing larger was tried. On three clean datasets with a success field, a ten-line script kept the same number of runs, so do not expect the tool to choose better ones. Nobody independent has reviewed these results yet.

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

<details>
<summary>Results for each type of task</summary>
<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tool_sim_dev/task_types-dark.svg">
  <img alt="Strict pass rate by task type for raw and curated. The largest gains are refusing to cancel shipped orders, 2% to 100%, and replacing an order, 52% to 91%. Refusing refunds and requests about another customer's order stay at 0% for both." src="docs/assets/tool_sim_dev/task_types-light.svg" width="860">
</picture>

</details>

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
- Plain question-and-answer datasets are not agent logs. The studio refuses them and says why.
- The studio cannot change a verdict yet.
- It prepares data. Training stays in Transformers, TRL or another library.

**Next:** wider support for runs from RL environments, starting with real Harbor jobs and then a reader for [Nacra](https://github.com/mendotaAI/nacra) rollouts.

## Documentation

| | |
| --- | --- |
| [User guide](docs/user_guide.md) | From installing to downloading your files, with pictures and fixes for common problems |
| [Command guide](docs/guide.md) | Every command, with examples |
| [Plain-text data](docs/guide.md#prepare-and-inspect-a-corpus) | Clean, deduplicate, filter and split a text corpus, with no extra packages. Shown on a public dataset in the [AG News report](docs/ag_news_ablation_report.md) |
| [Data schemas](docs/data_schemas.md) | The fields of each input, output and report |
| [TRL examples](examples/trl_integrations/README.md) | Train LoRA adapters on the files this tool writes |
| [Simulated shop](examples/tool_sim/README.md) | The benchmark's setup and all its scores |
| [Architecture](docs/architecture.md) and [decisions](docs/adr/README.md) | How it is built, and why |

## Contributing

Feedback, bug reports and code are welcome. If a log does not load, or a check gets something wrong, [open an issue](https://github.com/Imkumar80/llm-data-lab/issues) with a small made-up example. Never send a private log. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the project, and [SECURITY.md](SECURITY.md) how to report a security problem.

## License

Made by [Kumar R Shet](https://github.com/Imkumar80). The project grew from data work in [KannadaSLM](https://github.com/Imkumar80/KannadaSLM). [MIT licensed](LICENSE).

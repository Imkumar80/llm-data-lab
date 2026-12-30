# Your first log, step by step

This guide takes you from installing LLM Data Lab to downloading training files. You need no training experience, and your logs stay on your computer.

**Contents:** [Install](#1-install) · [Open the studio](#2-open-the-studio) · [Choose a log](#3-choose-a-log) · [Say which runs were good](#4-say-which-runs-were-good) · [Read the results](#5-read-the-results) · [Check the length](#6-check-the-length) · [Download](#7-download-the-files) · [If something goes wrong](#if-something-goes-wrong)

## Words used here

| Word | What it means |
| --- | --- |
| **Agent log** | A file of conversations between a user, an AI model and the tools it called |
| **Record** or **run** | One conversation in that file: one attempt at one task |
| **SFT** | Training a model by showing it good examples to copy |
| **DPO** | Training a model by showing it a good and a bad attempt at the same task |
| **Token** | A small piece of text, often part of a word. Models have a limit on how many they can read |

## 1. Install

You need Python 3.11 or newer. The easiest way is [uv](https://docs.astral.sh/uv/getting-started/installation/), which can also fetch Python for you. Open a terminal and run:

```bash
uv tool install "llm-data-lab[trajectories] @ https://github.com/Imkumar80/llm-data-lab/archive/refs/heads/main.zip"
```

If you would rather use pip, follow the [README](../README.md#1-install).

## 2. Open the studio

```bash
llm-data-lab studio
```

Your browser opens by itself. If it does not, copy the address from the terminal, including the part after `token=`. Keep the terminal open while you work.

![The start page, with a button for the made-up example and an area to drop a log file.](assets/guide/start.webp)

## 3. Choose a log

Click **Try the made-up example** first. It has 17 records, some broken on purpose, so you can see every kind of result.

For your own log, drop the file on the page. It can be JSONL, JSON or Parquet, with one conversation per record:

```json
{"messages": [{"role": "user", "content": "Weather in Goa?"}, {"role": "assistant", "content": "31C and sunny."}], "success": true}
```

The conversation can be under `messages`, `trajectory`, `conversations` or `steps`. If your agent calls tools, include their definitions under `tools`.

## 4. Say which runs were good

![The setup page, asking how to tell a pass from a fail.](assets/guide/setup.webp)

The studio cannot judge whether an answer was right. It needs your log to say so, and it lists the fields it found that might.

| Your log has | Choose |
| --- | --- |
| A field such as `success` or `resolved` | That field. Check that its pass and fail counts look right |
| A score for each run | **Use the reward**, then enter the lowest score that counts as a pass |
| Only runs you already trust | **Every run is a good example**. You get no DPO pairs |
| Nothing like that | **I don't know yet**. The logs are checked, but unlabelled runs are not exported |

Then click **Check the logs**.

## 5. Read the results

![A flow chart of where the 17 made-up records went.](assets/studio/overview.webp)

Every record ends in exactly one group. Click a group to see its records.

| Group | What it means |
| --- | --- |
| **Exported for SFT** | A good run, written to the SFT files |
| **Failed, used in a DPO pair** | A failed run, paired with a good run of the same task |
| **Failed, not used** | A failed run with no good run to pair it with |
| **Broken tool calls** | The run called a tool that does not exist, sent arguments that are not valid JSON, or never got an answer |
| **Ended on a server error** | The last tool result was a timeout, rate limit or server error, so the failure may not be the model's fault |
| **Duplicate** | Another record has the same conversation |
| **No pass or fail label** | Nothing says whether the run was good |
| **Could not be read** | The record is damaged |

Open a broken record to see the message that caused it, marked in red.

![A made-up run with its faulty tool call marked in red.](assets/studio/run.webp)

If you disagree with a reason, please [tell us](https://github.com/Imkumar80/llm-data-lab/issues). The tool can be wrong.

## 6. Check the length

Conversations longer than your model's limit are usually cut off in training. Open **Tokens**, click the model you will train and enter your limit. Red bars are too long.

![Token counts, with a chart of conversation lengths against a limit.](assets/studio/tokens.webp)

If the model's tokenizer is not on your computer yet, the studio downloads that one file from Hugging Face. Your log is not sent.

## 7. Download the files

Open **Export** and click **Download all as a zip**.

![The export page, listing each training file.](assets/guide/export.webp)

> [!IMPORTANT]
> Download before you stop the studio. It deletes its copies when it stops. Your original file is never changed.

- **`sft_trl` files** are for SFT, and **`dpo_pairs` files** are for DPO. Train on `train` and measure on `val`.
- **`curated`** holds every record after checking, including those left out.
- **`audit_report.json`** has the counts, settings and checksums.

Secrets are found by pattern and some can be missed, so look through the files before you share them. To train with them, see the [TRL examples](../examples/trl_integrations/README.md). To stop the studio, press `Ctrl+C` in the terminal.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `llm-data-lab` is not found | Run `uv tool update-shell`, then open a new terminal |
| The page does not open, or says you have no access | Copy the whole address from the terminal, including the part after `token=` |
| **No conversations could be read** | The file is not an agent log, or keeps its conversations under another name. Question-and-answer datasets do not work |
| **0 exported for SFT** | No run counted as a pass. Open **Export**, click **Change and check again** and choose another label |
| **No DPO pairs** | You need a good and a failed run of the same task, with the same system prompt and tools |
| Not enough free disk space | Start it with `llm-data-lab studio --work-dir FOLDER`, using a folder on a larger disk |
| A model will not download | Some, such as Llama, need you to accept a licence and log in to Hugging Face. You can also choose a `tokenizer.json` file |

Still stuck? [Open an issue](https://github.com/Imkumar80/llm-data-lab/issues) with the message you saw. Never attach a private log.

To do the same from the terminal, see the [command guide](guide.md).

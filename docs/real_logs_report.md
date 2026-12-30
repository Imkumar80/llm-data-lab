# Does `prepare` work on real agent logs?

`prepare` converts agent logs into training files and checks them. This is a test of that, not a benchmark: no training was run. Eight public sources, about 200 records each, 30 December 2026. "Before" is `prepare` at commit `6f63017`.

## 1. Results

Before the changes, **none of the eight produced a training row**. Seven had no record it could read; tau-bench was read but had no label the tool could use. All eight work now.

| Dataset | Layout | Before | After | Records | SFT rows | DPO pairs | Main reason records were left out |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| SWE-agent | `trajectory`, tool use written as text | No | Yes, `--label-field target` | 200 | 17 | 15 | 183 failed runs; 15 of them became DPO pairs |
| SWE-smith | `messages` as JSON text | No | Yes, `--label-field resolved` | 200 | 105 | 0 | 95 failed runs, no task was tried twice |
| SWE-rebench OpenHands | `trajectory` | No | Yes, `--label-field resolved` | 200 | 101 | 0 | 76 failed runs, 23 cut off at the step limit |
| Hermes | `conversations`, calls in `<tool_call>` tags | No | Yes, `--unlabelled pass` | 200 | 170 | 0 | 29 with answers to calls that were never made, 1 flagged INFRA |
| Toucan | `messages` as JSON text, older `function_call` | No | Yes, `--unlabelled pass` | 200 | 200 | 0 | None |
| tau-bench | `messages` | Read, 0 rows | Yes, `--label-field meta.is_correct` | 200 | 91 | 24 | 106 failed runs, 2 empty, 1 with an unanswered call |
| agent-traces (Claude Code) | each message as JSON text | No | Yes, `--unlabelled pass` | 30 | 25 | 0 | 4 with broken calls, 1 empty |
| Harbor | ATIF v1 `steps` | No | Yes, `--unlabelled pass` | 12 | 11 | 0 | 1 duplicate |

`--unlabelled pass` treats every record as a good example. It was used only where the data has no success field, so those row counts say nothing about quality.

Time and memory: seven sources took 1 to 23 seconds. OpenHands took 31 seconds for 57 MB. Memory peaked at 1.0 GB for a 75 MB file, because the whole catalog is held in memory. A multi-gigabyte log would not fit on most computers. (Later versions no longer do this; see the [5 GB benchmark](large_log_benchmark.md).)

## 2. Wrong decisions found

**How this was checked.** A separate script that shares no code with the tool compared all 720 exported rows with their raw records: every message, tool call and argument. Ten records per dataset were also read in condensed form (start, end, counts and errors), along with the cause of every VOID and INFRA. Claude wrote the fixes and also did this review, so nobody independent has confirmed the judgements, especially those on INFRA.

"First run" below means the new layouts were readable but no rule had been fixed yet.

| Check | First run | After fixes |
| --- | --- | --- |
| Messages, calls or arguments lost or changed, apart from marked redactions and the tau-bench roles below | – | 0 of 720 rows |
| Runs wrongly found to have broken tool calls (VOID) | 280 of 336 | 1 of 57 |
| Runs wrongly marked INFRA | 25 of 25 | 1 of 1 |
| DPO pairs that compare different tasks (tau-bench) | 14 of 32 | 0 of 24 |
| DPO pairs that compare different tasks (SWE-agent) | 0 of 15 | 0 of 15 |

**Correction.** The first version of this report said that none of the remaining VOID findings were wrong. In fact 20 of those 76 were, all in tau-bench, and 11 of them were successful runs. They are described below, and the table is corrected.

What was wrong:

- **A final call was treated as broken (225 runs).** Agents end with `finish` or `submit`, which nothing answers. This rejected all 107 successful OpenHands runs. Runs cut off in the middle of ordinary work are still rejected.
- **Parallel calls in the older OpenAI format were not linked to their answers (35 runs).** In this format, the calls would also have been dropped from the training rows without a warning.
- **Tool results stored as user messages (20 runs, tau-bench).** One model's file gives every tool result the `user` role, so each call looked unanswered. The role is now corrected, but only if the record has no tool messages at all, every call is directly followed by user messages, and at least one of them is a JSON object or list. That fixes 19 of the 20. The last one has a single short text result, which could just as well be a person's reply, so it is still rejected. Only one dataset needs this.
- **Text that mentions an error was read as a server failure (21 runs).** Nearly all of it was code or logs: a test that returns status 500, a comment about timeouts, or line number 500 after the word "status". An error now counts only near the start of a tool's output.
- **Pairs were matched on the opening message.** Many customer-service tasks open with the same generic request. Pairs are now refused unless both runs carry the same task ids. This includes the case where only one run has an id, which let one wrong pair through during this rerun. Logs without any task id are still at risk.
- **Redaction removed code.** All 177 "secrets" in SWE-agent were function calls such as `token = self.make_token_2(...)`. Decorators in diffs were taken for email addresses, and PDF tables for phone numbers.

Still wrong, and not changed:

- **The one remaining INFRA flag looks wrong.** The last tool result is a simulated diagnostic whose own subject is a connection error.
- **Most redacted email addresses are not personal.** They are mainly `example.com`-style placeholders and the agent's own address in the OpenHands system prompt. Existing tests require placeholders to be redacted.
- **Secrets without a digit are missed by design.** The few such values found looked like test placeholders. No real-looking secret was found in the exported files, but the search was pattern-based.

**INFRA now looks at the last tool result.** A run is left out only when its last tool result is a timeout, 429 or 5xx, even if the agent then writes a closing message. Of the four runs flagged before, one is still flagged, one is rejected for a broken call instead, and two are kept. The summary counts runs that hit such an error earlier but carried on: 1 in OpenHands and 2 in agent-traces. The simulated-shop experiment keeps its own rule, and rebuilding its data with this code gives exactly the published rows.

**The 29 Hermes records are really broken.** Each has more tool answers than calls, for example one call followed by three answers, and all of them stop there without a reply.

## 3. What a user still has to do by hand

| Source | By hand |
| --- | --- |
| All | Convert Parquet downloads to JSONL. Find the success field and name it with `--label-field`. |
| SWE-agent | Tool use is plain text, so the checks for broken calls, server errors and retries see nothing. There are no tool definitions. |
| SWE-smith | The same applies to 150 of 200 records, which write calls as text. Tool definitions are not in the data. |
| OpenHands | Nothing else. |
| Hermes | The system prompt still describes the `<tool_call>` format, although calls are now structured. Remove that text if your chat template adds its own. |
| Toucan | Rename `available_tools` to `tools`; otherwise the tool definitions are not exported. |
| tau-bench | Add tool definitions. Remove the simulated user's stop marker. The dataset lists no licence, so ask before using it. |
| agent-traces | Decide which sessions were good. Long sessions mix several requests, and one label cannot describe them. |
| Harbor | Pass a job folder, so that `result.json` supplies the label. Agents such as Terminus write commands as text, as in SWE-agent. |

Harbor job folders were tested only with made-up folders that follow Harbor's source code (`c2ba50d`), because its repository contains no finished job. **Try one real job before relying on this.** A reward of exactly 1 is a pass and 0 is a fail; anything between stays unlabelled unless `--pass-reward` is given. A trial whose reward Harbor marks invalid becomes INFRA. ATIF v2 is refused with a clear message.

## 4. Five facts worth showing on an analytics page

1. **Where every record went:** passed, failed, cut off, broken, unreadable, with a link to each one. This is what exposed the `finish` bug.
2. **Tasks with both a pass and a fail.** This decides whether DPO is possible. SWE-smith had 0 such tasks in 200; OpenHands had 1 in 199.
3. **Run length by outcome.** Failed runs were longer: a median of 64 turns against 55 in OpenHands, and 29 against 22 in SWE-smith.
4. **Error rate per tool.** In tau-bench one booking tool failed in 24 of 52 calls, while the average was 6%.
5. **What the text consists of, and how much is repeated.** Tool output is 70% of the OpenHands text, and 144 of 200 runs there made the same call three or more times.

## 5. Verdict

A ten-line script (keep records whose success field is true, copy the messages) was run on the same files:

| | SWE-agent | SWE-smith | OpenHands | Hermes | Toucan | tau-bench | agent-traces |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ten-line script | 17 | 105 | 107 | 200 | 200 | 91 | 29 |
| `prepare` | 17 | 105 | 101 | 170 | 200 | 91 | 25 |

**Where the tool helps**

- Reading different layouts into one format, with loss masks. The script leaves Hermes, SWE-agent and Toucan in formats that a trainer cannot use directly.
- Finding broken conversations: 56 records with unanswered or unmatched calls, or runs cut off at a limit.
- Redaction, and refusing DPO pairs that compare different tasks.
- An audit report that says why each group was left out.

**Where a short script does as well**

- Choosing which runs to keep in a clean dataset with a success field. In SWE-agent, SWE-smith and tau-bench, both approaches kept the same number of runs.
- Removing duplicates: one was found in 1,242 records.
- INFRA filtering: its one flag here looks wrong. In the larger Toucan sample below, 8 of 9 flags were real errors, but most of those runs still ended with a useful answer.

Before this test, a user with real logs would have got nothing from `prepare`. It now reads common layouts correctly, but its value on clean public data is conversion and checking, not better selection.

## 6. Would training on `prepare` output beat a simple script?

**No study is worth running on these two datasets: the simple script (C) and `prepare` (D) produce nearly the same training data.** This was measured before any training, on fresh records: the 1,693 Hermes records not used above (the file holds only 1,893) and 2,000 Toucan records from ten other shards.

- **B:** every record, converted, with tool outputs trained on.
- **C:** drop records with invalid JSON arguments and exact duplicates, mask tool outputs.
- **D:** `prepare --unlabelled pass`.

All three use the tool's own converter and the Qwen3-4B tokenizer, so only the choice of records, masks and redactions differs. Without that converter, a simple script could not read these formats.

| | Rows | Trained-on tokens | Length p50 / p90 / p99 | Over 8,192 tokens |
| --- | ---: | ---: | --- | ---: |
| Hermes B | 1,693 | 773,221 | 3,038 / 3,561 / 3,967 | 0 |
| Hermes C | 900 | 356,694 | 1,892 / 2,858 / 3,822 | 0 |
| Hermes D | 762 | 345,935 | 1,960 / 2,893 / 3,837 | 0 |
| Toucan B | 2,000 | 5,735,946 | 3,865 / 12,944 / 20,680 | 448 |
| Toucan C | 1,977 | 2,262,365 | 3,818 / 12,839 / 20,680 | 436 |
| Toucan D | 1,878 | 2,099,287 | 3,723 / 12,531 / 19,789 | 389 |

| | Rows that differ | First arm's trained-on tokens missing from D | D's trained-on tokens missing from the first arm |
| --- | ---: | ---: | ---: |
| Hermes, C and D | 25.3% | 3.6% | 0.6% |
| Toucan, C and D | 9.7% | 7.3% | 0.1% |
| Hermes, B and D | 60.3%, or 100% counting masks | 55.5% | 0.6% |
| Toucan, B and D | 10.8%, or 100% counting masks | 63.4% | 0.1% |

A row differs if only one side has it or if any of its text changed. B differs a lot from D, but mostly through masking and invalid JSON, which the simple script handles too. So B against D would not show what the tool adds.

**Who was right where C and D disagree.** 38 disagreements were read: 5 broken Hermes records, 4 undeclared Toucan tools, all 9 INFRA flags and 20 changed records. The counts below cover every dropped record and come from a script that checks for the pattern.

| Disagreement | Records | Right |
| --- | ---: | --- |
| Hermes: answers to calls that were never made | 138 | `prepare`. But they hold only 3.0% of C's tokens |
| Toucan: the call names a tool that does not exist, or is malformed | 40 | `prepare` |
| Toucan: the tool is missing from the `tools` field, but it is listed in the prompt and it answered | 50 | The simple script. The dataset's two tool lists disagree |
| Toucan: last tool result is a server error | 9 | Mixed. 8 errors were real, but most of those runs still gave a useful answer; 1 was a "no data" reply with status 500 |
| Redacted emails, phone numbers and secrets | 183 | Neither for training. In the 20 read, the values were placeholders, sample data or public phone lines, plus one run with repeated failed calls collapsed |

**A bigger loss than any rule.** Both C and D drop 793 of the 1,693 Hermes records because their arguments are not valid JSON. In 787 of them the call is written as a Python dictionary, which could be converted safely. This was not added, because only one dataset needs it.

## 7. Can BFCL score a local Qwen3-4B adapter?

**Yes, without paid APIs, but not with its own adapter option.** The Berkeley Function Calling Leaderboard (`bfcl-eval` 2026.3.23, code and data Apache-2.0) was installed in a separate environment. Generation and scoring ran offline on 7 tasks from 5 categories. A stub server gave fixed answers, so **no model has been scored yet**, and serving with vLLM was not tested.

Three things to know first:

- **`--lora-modules` does not score the adapter.** BFCL loads it but sends every request to the base model; all 47 test requests did. The scores would silently be the base model's. Merge the adapter into the model, or serve it separately under the name BFCL asks for, and use `--skip-server-setup`.
- **There is no self-hosted Qwen3-4B entry.** The one that exists calls Alibaba's paid API. The self-hosted entry is for Qwen3-4B-Instruct-2507, a different model, and omits the empty think block our adapters were trained with. A wrapper of about ten lines fixes both; with it, all 7 opening prompts had the same tokens as our template.
- **Use a separate environment on a Linux disk.** It pins old versions (`numpy` 1.26.4, `vllm` 0.8.5). Installing on the Windows-mounted drive failed. Without GPU packages it takes 1.6 GB.

| Subset | Tasks | Use |
| --- | ---: | --- |
| `simple_python`, `multiple`, `parallel`, `parallel_multiple` | 1,000 | Yes: correct calls |
| `irrelevance`, `live_irrelevance` | 1,124 | Yes: knowing when not to call a tool |
| `live_simple`, `live_multiple` | 1,311 | Yes: real user requests |
| `multi_turn_base` | 200 | Yes: closest to agent logs, and the slowest |
| `web_search` | 100 | No: needs a SerpAPI key |
| `memory`, Java, JavaScript, `format_sensitivity` | – | No: not what the data trains |

## Sources

Samples were streamed and are not in this repository. The text inside them was treated only as data.

| Source | Revision | Licence |
| --- | --- | --- |
| nebius/SWE-agent-trajectories | `68195a1` | CC-BY-4.0 |
| SWE-bench/SWE-smith-trajectories (`tool` split) | `08e109b` | MIT |
| nebius/SWE-rebench-openhands-trajectories | `3545538` | CC-BY-4.0 |
| NousResearch/hermes-function-calling-v1 (`func-calling.json`) | `dae3e1d` | Apache-2.0 |
| Agent-Ark/Toucan-1.5M (`Kimi-K2`) | `0df3cf3` | Apache-2.0 |
| AgentSuite/tau-bench-trajectories | `382e57d` | None listed; used for local testing only |
| trace-commons/agent-traces | `112ebd4` | CC-BY-4.0 |
| harbor-framework/harbor | `c2ba50d` | Apache-2.0 |

The samples in sections 1 to 5 take the first records of up to ten files per source, so they are not random. In section 6, Hermes uses all remaining records, and Toucan uses random rows from one random part of each of ten random shards.

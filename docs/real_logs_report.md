# Does `prepare` work on real agent logs?

A test of the tool, not a benchmark: no training was run. Eight public sources, about 200 records each, 30 December 2026. "Before" is `prepare` at commit `6f63017`.

## 1. Results

Before the changes, **none of the eight produced a training row**. Seven had no record it could read; tau-bench was read but had no label the tool could use. All eight work now.

| Dataset | Layout | Before | After | Records | SFT rows | DPO pairs | Main reason records were left out |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| SWE-agent | `trajectory`, tool use written as text | No | Yes, `--label-field target` | 200 | 17 | 15 | 183 failed runs; 15 of them became DPO pairs |
| SWE-smith | `messages` as JSON text | No | Yes, `--label-field resolved` | 200 | 105 | 0 | 95 failed runs, no task was tried twice |
| SWE-rebench OpenHands | `trajectory` | No | Yes, `--label-field resolved` | 200 | 101 | 0 | 75 failed runs, 23 cut off at the step limit, 1 flagged INFRA |
| Hermes | `conversations`, calls in `<tool_call>` tags | No | Yes, `--unlabelled pass` | 200 | 170 | 0 | 29 where calls and answers do not pair up |
| Toucan | `messages` as JSON text, older `function_call` | No | Yes, `--unlabelled pass` | 200 | 200 | 0 | None |
| tau-bench | `messages` | Read, 0 rows | Yes, `--label-field meta.is_correct` | 200 | 80 | 24 | 98 failed runs, 20 with an unanswered call, 2 empty |
| agent-traces (Claude Code) | each message as JSON text | No | Yes, `--unlabelled pass` | 30 | 24 | 0 | 3 with broken calls, 2 flagged INFRA, 1 empty |
| Harbor | ATIF v1 `steps` | No | Yes, `--unlabelled pass` | 12 | 11 | 0 | 1 duplicate |

`--unlabelled pass` treats every record as a good example. It was used only where the data has no success field, so those row counts say nothing about quality.

Time and memory: seven sources took 1 to 23 seconds. OpenHands took 31 seconds for 57 MB. Memory peaked at 1.0 GB for a 75 MB file, because the whole catalog is held in memory. A multi-gigabyte log would not fit on most computers.

## 2. Wrong decisions found

**How this was checked.** A separate script that shares no code with the tool compared all 708 exported rows with their raw records: every message, tool call and argument. Ten records per dataset were also read in condensed form (start, end, counts and errors), along with the cause of every VOID and INFRA. Claude wrote the fixes and also did this review, so nobody independent has confirmed the judgements, especially those on INFRA.

"First run" below means the new layouts were readable but no rule had been fixed yet.

| Check | First run | After fixes |
| --- | --- | --- |
| Messages, calls or arguments lost or changed, apart from marked redactions | – | 0 of 708 rows |
| Runs wrongly found to have broken tool calls (VOID) | 260 of 336 | 0 of 76 |
| Runs wrongly marked INFRA | 25 of 25 | 4 of 4 |
| DPO pairs that compare different tasks (tau-bench) | 14 of 32 | 0 of 24 |
| DPO pairs that compare different tasks (SWE-agent) | 0 of 15 | 0 of 15 |

What was wrong:

- **A final call was treated as broken (225 runs).** Agents end with `finish` or `submit`, which nothing answers. This rejected all 107 successful OpenHands runs. Runs cut off in the middle of ordinary work are still rejected.
- **Parallel calls in the older OpenAI format were not linked to their answers (35 runs).** In this format, the calls would also have been dropped from the training rows without a warning.
- **Text that mentions an error was read as a server failure (21 runs).** Nearly all of it was code or logs: a test that returns status 500, a comment about timeouts, or line number 500 after the word "status". An error now counts only near the start of a tool's output.
- **Pairs were matched on the opening message.** Many customer-service tasks open with the same generic request. Pairs are now refused when the logs' own task ids differ. Logs without a task id are still at risk.
- **Redaction removed code.** All 177 "secrets" in SWE-agent were function calls such as `token = self.make_token_2(...)`. Decorators in diffs were taken for email addresses, and PDF tables for phone numbers.

Still wrong, and not changed:

- **The four remaining INFRA flags look wrong too.** They are a command that hit the agent's own time limit, a password prompt that timed out, errors from the site the agent was building, and an error inside a simulated diagnostic. All four runs carried on. The rule counts an error as solved only if the same call later succeeds. "The run ended on this error" may be a better test, but that is a design decision.
- **Most redacted email addresses are not personal.** They are mainly `example.com`-style placeholders and the agent's own address in the OpenHands system prompt. Existing tests require placeholders to be redacted.
- **Secrets without a digit are missed by design.** The few such values found looked like test placeholders. No real-looking secret was found in the exported files, but the search was pattern-based.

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
| `prepare` | 17 | 105 | 101 | 170 | 200 | 80 | 24 |

**Where the tool helps**

- Reading different layouts into one format, with loss masks. The script leaves Hermes, SWE-agent and Toucan in formats that a trainer cannot use directly.
- Finding broken conversations: 76 records with unanswered or unmatched calls, or runs cut off at a limit.
- Redaction, and refusing DPO pairs that compare different tasks.
- An audit report that says why each group was left out.

**Where a short script does as well**

- Choosing which runs to keep in a clean dataset with a success field. In SWE-agent and SWE-smith, both approaches kept exactly the same runs.
- Removing duplicates: one was found in 1,242 records.
- INFRA filtering: none of its flags were right here, so it currently costs data rather than saving it.

Before this test, a user with real logs would have got nothing from `prepare`. It now reads common layouts correctly, but its value on clean public data is conversion and checking, not better selection.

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

The samples take the first records of up to ten files per source, so they are not random.

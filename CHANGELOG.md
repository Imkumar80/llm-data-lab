# Changelog

## 0.1.0 (not released yet)

- `studio`: open agent logs in the browser, see where every record went, read runs, compare DPO pairs, count tokens and download the training files.
- `prepare`: turn agent logs into SFT and DPO files with one command.
- Reads OpenAI, Anthropic, ShareGPT, `trajectory`, JSON-as-text and Harbor ATIF v1 logs.
- Large logs use several processes and far less memory. See the [5 GB benchmark](docs/large_log_benchmark.md).
- `ingest` and `curate`: the two halves of `prepare`, with rules you can change.
- `clean`, `dedupe`, `filter`, `split`, `stats` and `overlap` for plain-text data.
- Needs Python 3.11 or newer. Tested on Linux and Windows.

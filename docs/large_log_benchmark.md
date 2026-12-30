# A 5 GB agent log

Measured on 30 December 2026. The question was whether `prepare` and the studio can handle a multi-gigabyte log on one computer, and whether the rewrite that made this practical changed the output.

## Results

`llm-data-lab prepare`, before (commit 3746c78, one process) and after (8 processes):

| Log | Time before | Time after | Peak memory before | Peak memory after |
| --- | ---: | ---: | ---: | ---: |
| 250 MB | 131 s | 22 s | 1.9 GB | 1.5 GB |
| 500 MB | 263 s | 41 s | 3.0 GB | 1.6 GB |
| 1 GB | 604 s | 81 s | 4.5 GB | 1.8 GB |
| 5 GB | 2,677 s | 398 s | 18.7 GB | 2.9 GB |

Every row of every Parquet file was the same before and after, at all four sizes. The speed comes from using more processes: total processor time stayed about the same (2,516 s and 2,475 s at 5 GB).

The same 5 GB file through `llm-data-lab studio`, uploaded in a headless Chromium browser:

| Step | Result |
| --- | ---: |
| Upload and open | 81 s |
| Read and redact | 245 s |
| Check | 82 s |
| Write | 95 s |
| **Upload to finished overview** | **504 s** |
| Peak memory, without the browser | 3.2 GB |
| Peak temporary disk use, including the uploaded copy | 8.9 GB |
| List or open a record | under 0.1 s |
| First text search | 7.8 s |
| Download everything as a zip | 23 s |

Of 17,400 runs, 8,040 were exported for SFT and 997 failed runs were used in DPO pairs. 6,736 failed runs were not used, 1,626 had a tool call without a result, and 1 ended on a server error.

## Setup

- **Data:** the first 5.0 GB, in file order, of [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) (CC-BY-4.0), revision `35455389ab51bf5e2306bfd436ef72d0f98bf882`. Smaller sizes are the start of the same file. The label field is `resolved`.
- **Computer:** Intel i9-14900K (32 threads), 62 GB of memory visible to WSL2, files on a Windows drive.
- **Software:** Python 3.12.16, pyarrow 27.0.0, pydantic 2.14.4.
- **Memory** is the peak, sampled during the run, of the memory used by all processes together.

## Limits

- One run per size, on one dataset with long records (about 290 KB each). Logs with many short records will behave differently.
- The computer was shared, and the before, after, and studio runs partly overlapped. Treat the times as approximate.
- Memory still grows with the number of records. Nothing above 5 GB was tried.

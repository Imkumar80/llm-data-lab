# Contributing

Thank you for helping. Bug reports, feedback and small fixes are as welcome as new code.

## Report a problem

[Open an issue](https://github.com/Imkumar80/llm-data-lab/issues) with the command you ran, what you expected, and what happened. A log format that does not load is a good report: add one small made-up record in the same shape. **Never post a private log or a real secret.**

## Set up the project

You need Python 3.11 or newer.

```bash
git clone https://github.com/Imkumar80/llm-data-lab.git
cd llm-data-lab
python -m venv .venv
source .venv/bin/activate               # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,trajectories]"
python -m pytest
ruff check .
```

The tests use small made-up data and download nothing. To check an installed copy the way a new user would use it, run `tests/smoke_studio.py` outside the repository.

The landing page has its own instructions in [frontend/README.md](frontend/README.md).

## Send a change

1. For anything large, open an issue first, so we can agree on the approach.
2. Keep each pull request to one subject, and add a test that fails without your change.
3. Run the tests and `ruff check .`. GitHub runs them again on Linux, Windows and macOS.

A few rules keep the results honest:

- A record that is left out must have a reason that people can see.
- Do not loosen a check only to keep more rows.
- Report a benchmark only if you ran it, with its limits.
- Tests must not contain real logs, secrets or data without a license.

Larger decisions are recorded in [docs/adr](docs/adr/README.md).

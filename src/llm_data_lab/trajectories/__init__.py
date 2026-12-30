"""Agent-trajectory ingestion and curation.

This module stays free of third-party imports so the CLI can list its options
without the optional ``[trajectories]`` dependencies installed.
"""

ADAPTER_NAMES = ("openai_jsonl",)
SCRUB_MODES = ("redact", "quarantine", "off")
UNLABELLED_MODES = ("skip", "pass")
OPTIONAL_DEPENDENCIES = ("blake3", "cel", "pyarrow", "pydantic", "yaml")

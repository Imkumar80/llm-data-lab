"""Adapters that map external trace formats to canonical trajectories."""

from llm_data_lab.trajectories.adapters.base import IngressAdapter
from llm_data_lab.trajectories.adapters.openai_jsonl import OpenAIJsonlAdapter


def get_adapter(name: str) -> IngressAdapter:
    if name == OpenAIJsonlAdapter.name:
        return OpenAIJsonlAdapter()
    raise ValueError(f"Unknown trajectory adapter {name!r}")

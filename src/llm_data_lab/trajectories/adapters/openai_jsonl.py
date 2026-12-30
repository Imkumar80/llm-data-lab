"""Adapter for OpenAI and Anthropic tool-call conversations stored as JSONL."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from llm_data_lab.pipeline import read_jsonl
from llm_data_lab.trajectories.adapters.harbor import convert_atif, is_atif, iter_job
from llm_data_lab.trajectories.adapters.shapes import normalize
from llm_data_lab.trajectories.schema import (
    QUARANTINED_VERDICTS,
    Step,
    ToolCall,
    Trajectory,
    Verdict,
    canonical_json,
)

ROLES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
}
THINKING_FIELDS = ("thinking", "reasoning_content", "reasoning")
VERDICT_ALIASES = {"pass": Verdict.GENUINE_PASS, "fail": Verdict.GENUINE_FAIL}
TEXT_BLOCKS = {"text", "input_text", "output_text"}


def _parse_arguments(value: Any) -> dict[str, Any]:
    """Return the ToolCall argument fields, keeping malformed input verbatim."""
    if value is None or value == "":  # Some providers send "" for a call without arguments.
        return {"arguments": {}}
    if isinstance(value, dict):
        return {"arguments": value}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, RecursionError):
            parsed = None
        if isinstance(parsed, dict):
            return {"arguments": parsed}
        return {"arguments": {}, "valid_schema": False, "raw_arguments": value}
    return {"arguments": {}, "valid_schema": False, "raw_arguments": canonical_json(value)}


def _tool_call(call_id: Any, name: Any, arguments: Any) -> ToolCall:
    fields = _parse_arguments(arguments)
    if not isinstance(name, str) or not name:
        name = ""
        fields["valid_schema"] = False
    return ToolCall(id=call_id if isinstance(call_id, str) else "", name=name, **fields)


def _openai_tool_call(call: Any, where: str) -> ToolCall:
    if not isinstance(call, dict):
        raise TypeError(f"{where}: each tool call must be an object")
    function = call.get("function")
    if not isinstance(function, dict):
        # Unknown call type: keep the whole call as malformed arguments.
        return _tool_call(call.get("id"), None, canonical_json([call]))
    return _tool_call(call.get("id"), function.get("name"), function.get("arguments"))


class _Conversation:
    """Collects steps for one record."""

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.metadata: dict[str, dict[str, Any]] = {}
        self.unsupported_blocks = 0

    def add(self, role: str, *, metadata: dict[str, Any] | None = None, **fields: Any) -> None:
        idx = len(self.steps)
        self.steps.append(Step(idx=idx, role=role, **fields))
        if metadata:
            self.metadata[str(idx)] = metadata

    def text(self, content: Any, where: str) -> str | None:
        """Flatten string or block content into text."""
        if content is None or isinstance(content, str):
            return content
        if isinstance(content, dict):
            return canonical_json(content)
        if not isinstance(content, list):
            raise TypeError(f"{where}: content must be a string, object, or list")
        return "\n".join(self.block_text(block, where) for block in content)

    def block_text(self, block: Any, where: str) -> str:
        if isinstance(block, str):
            return block
        if not isinstance(block, dict):
            raise TypeError(f"{where}: each content block must be an object")
        if block.get("type") in TEXT_BLOCKS and isinstance(block.get("text"), str):
            return block["text"]
        self.unsupported_blocks += 1
        return "[UNSUPPORTED_CONTENT]"

    def add_message(self, message: Any, where: str) -> None:
        if not isinstance(message, dict):
            raise TypeError(f"{where}: expected an object")
        fields = dict(message)
        raw_role = fields.pop("role", None)
        role = ROLES.get(raw_role) if isinstance(raw_role, str) else None
        if role is None:
            raise ValueError(f"{where}: role must be one of {', '.join(ROLES)}")
        content = fields.pop("content", None)

        thinking: list[str] = []
        for name in THINKING_FIELDS:
            if isinstance(fields.get(name), str):
                value = fields.pop(name)
                if value and value not in thinking:
                    thinking.append(value)
        calls = fields.pop("tool_calls", None) or []
        if not isinstance(calls, list):
            raise TypeError(f"{where}: tool_calls must be a list")
        tool_calls = [_openai_tool_call(call, where) for call in calls]
        step_fields: dict[str, Any] = {}
        if isinstance(fields.get("tool_call_id"), str):
            step_fields["tool_call_id"] = fields.pop("tool_call_id")
        if type(fields.get("latency_ms")) is int:
            step_fields["latency_ms"] = fields.pop("latency_ms")
        # Null leftovers (for example "refusal": null) carry no information.
        metadata = {name: value for name, value in fields.items() if value is not None}

        texts: list[str] = []
        emitted = False
        if isinstance(content, list) and role != "tool":
            for block in content:
                kind = block.get("type") if isinstance(block, dict) else None
                if kind == "thinking" and isinstance(block.get("thinking"), str):
                    thinking.append(block["thinking"])
                elif kind == "tool_use":
                    tool_calls.append(
                        _tool_call(block.get("id"), block.get("name"), block.get("input"))
                    )
                elif kind == "tool_result":
                    if texts:
                        self.add(role, content="\n".join(texts))
                        texts = []
                    call_id = block.get("tool_use_id")
                    self.add(
                        "tool",
                        content=self.text(block.get("content"), where),
                        tool_call_id=call_id if isinstance(call_id, str) else None,
                        metadata={"is_error": True} if block.get("is_error") is True else None,
                    )
                    emitted = True
                else:
                    texts.append(self.block_text(block, where))
            text = "\n".join(texts) if texts else None
        else:
            text = self.text(content, where)

        if emitted and text is None and not (thinking or tool_calls or step_fields):
            # The message held only tool results; attach leftovers to the last one.
            if metadata:
                self.metadata.setdefault(str(len(self.steps) - 1), {}).update(metadata)
            return
        self.add(
            role,
            content=text,
            thinking="\n".join(thinking) or None,
            tool_calls=tool_calls,
            metadata=metadata,
            **step_fields,
        )


def _declared_tools(row: dict[str, Any], where: str) -> list[str]:
    """Collect tool names from ``declared_tools`` and ``tools`` definitions."""
    names: list[str] = []
    declared = row.get("declared_tools") or []
    definitions = row.get("tools") or []
    if not isinstance(declared, list) or not all(isinstance(name, str) for name in declared):
        raise TypeError(f"{where}: declared_tools must be a list of strings")
    if not isinstance(definitions, list):
        raise TypeError(f"{where}: tools must be a list")
    names.extend(declared)
    for definition in definitions:
        if not isinstance(definition, dict):
            raise TypeError(f"{where}: each tool definition must be an object")
        function = definition.get("function")
        name = function.get("name") if isinstance(function, dict) else definition.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: each tool definition needs a name")
        names.append(name)
    return list(dict.fromkeys(names))


def _convert(row: dict[str, Any], record_number: int) -> Trajectory:
    where = f"Record {record_number}"
    untrained: set[int] = set()
    try:
        if is_atif(row):
            row, untrained = convert_atif(row)
        else:
            row = normalize(row)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    messages = row["messages"]

    conversation = _Conversation()
    if row.get("system") is not None:  # Anthropic keeps the system prompt at the top level.
        conversation.add("system", content=conversation.text(row["system"], f"{where}, system"))
    for message_number, message in enumerate(messages, 1):
        first = len(conversation.steps)
        conversation.add_message(message, f"{where}, message {message_number}")
        if message_number - 1 in untrained:
            for step in conversation.steps[first:]:
                step.loss_mask = 0

    verdict = row.get("verdict")
    if verdict is None:
        verdict = Verdict.PENDING
    elif isinstance(verdict, str) and verdict.lower() in VERDICT_ALIASES:
        verdict = VERDICT_ALIASES[verdict.lower()]
    elif verdict not in [item.value for item in Verdict]:
        raise ValueError(f"{where}: unknown verdict")
    verdict = Verdict(verdict)

    trajectory_id = row.get("trajectory_id")
    if trajectory_id is None:
        trajectory_id = f"record-{record_number:06d}"
    source = row.get("source")

    consumed = {"messages", "system", "declared_tools", "trajectory_id", "verdict", "reward"}
    if isinstance(source, str):
        consumed.add("source")
    extra = {name: value for name, value in row.items() if name not in consumed}
    reserved = {"step_metadata", "unsupported_content_blocks", "source_reward"} & extra.keys()
    if reserved:
        raise ValueError(f"{where}: reserved field name {sorted(reserved)[0]!r}")
    if conversation.metadata:
        extra["step_metadata"] = conversation.metadata
    if conversation.unsupported_blocks:
        extra["unsupported_content_blocks"] = conversation.unsupported_blocks
    reward = row.get("reward")
    if reward is not None and verdict in QUARANTINED_VERDICTS:
        # The schema clears this reward, so keep the source value for later review.
        extra["source_reward"] = reward

    return Trajectory(
        trajectory_id=trajectory_id,
        source=source if isinstance(source, str) else OpenAIJsonlAdapter.name,
        declared_tools=_declared_tools(row, where),
        steps=conversation.steps,
        verdict=verdict,
        reward=reward,
        extra=extra,
    )


def _parse_line(line: bytes, record_number: int) -> dict[str, Any]:
    where = f"Record {record_number}"
    try:
        row = json.loads(line.decode("utf-8-sig" if record_number == 1 else "utf-8"))
    except UnicodeDecodeError:
        raise ValueError(f"{where}: not valid UTF-8") from None
    except (ValueError, RecursionError):
        raise ValueError(f"{where}: invalid JSON") from None
    if not isinstance(row, dict):
        raise TypeError(f"{where}: each line must be a JSON object")
    return row


def _convert_checked(row: dict[str, Any], record_number: int) -> Trajectory:
    try:
        return _convert(row, record_number)
    except ValidationError as exc:
        fields = sorted({str(error["loc"][0]) for error in exc.errors() if error["loc"]})
        raise ValueError(
            f"Record {record_number}: invalid value for {', '.join(fields) or 'record'}"
        ) from None


def _json_document(path: Path) -> list[Any] | None:
    """Read a ``.json`` file holding one record or a list; None when it is really JSONL."""
    if path.suffix.lower() != ".json":
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, list) else [value]


class OpenAIJsonlAdapter:
    """Reads one conversation per line, a ``.json`` file, or a Harbor job folder.

    The layout of each record is detected; see ``shapes.normalize`` and ``harbor``.
    """

    name = "openai_jsonl"

    def iter_trajectories(
        self, path: str | Path, on_error: Callable[[str], None] | None = None
    ) -> Iterator[tuple[int, Trajectory]]:
        for record_number, place, record in self.iter_records(path, on_error):
            try:
                trajectory = self.convert(record_number, place, record)
            except (TypeError, ValueError) as exc:
                if on_error is None:
                    raise
                on_error(str(exc))
                continue
            yield record_number, trajectory

    def convert(self, record_number: int, place: str, record: Any) -> Trajectory:
        """Convert one item from ``iter_records``; errors name ``place``."""
        try:
            if isinstance(record, bytes):
                record = _parse_line(record, record_number)
            if not isinstance(record, dict):
                raise TypeError(f"Record {record_number}: must be a JSON object")
            return _convert_checked(record, record_number)
        except (TypeError, ValueError) as exc:
            message = str(exc).replace(f"Record {record_number}", place, 1)
            raise type(exc)(message) from None

    def iter_records(
        self, path: str | Path, on_error: Callable[[str], None] | None = None
    ) -> Iterator[tuple[int, str, Any]]:
        """Yield ``(record_number, place, record)`` without converting anything."""
        path = Path(path)
        documents: Iterator[tuple[str, Any]] | None = None
        if path.is_dir():
            documents = iter_job(path, on_error)
        else:
            rows = _json_document(path)
            if rows is not None:
                documents = ((f"Record {n}", row) for n, row in enumerate(rows, 1))
        if documents is not None:
            for record_number, (place, row) in enumerate(documents, 1):
                yield record_number, place, row
            return
        if on_error is None:
            for record_number, row in enumerate(read_jsonl(path), 1):
                yield record_number, f"Record {record_number}", row
            return
        # Read bytes, so that one badly encoded line does not end the whole file.
        with path.open("rb") as handle:
            for record_number, line in enumerate(handle, 1):
                if line.strip():
                    yield record_number, f"Record {record_number}", line

"""Recognise common log layouts and rewrite each record with an OpenAI ``messages`` list."""

from __future__ import annotations

import json
import re
from typing import Any

# The older OpenAI "function" role, ShareGPT speakers, and SWE-agent's "ai".
ROLE_ALIASES = {"human": "user", "gpt": "assistant", "ai": "assistant", "function": "tool"}
CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
RESPONSE_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
FIELD_NAME_RE = re.compile(r"[A-Za-z_][\w.-]{0,39}")


def describe_fields(value: Any) -> str:
    """Name the fields of an object without repeating anything that could be content."""
    if not isinstance(value, dict):
        return f"found a {type(value).__name__}"
    names = [name for name in value if FIELD_NAME_RE.fullmatch(name)][:20]
    hidden = len(value) - len(names)
    text = ", ".join(names) or "none"
    return f"fields found: {text}{f' and {hidden} more' if hidden else ''}"


def parse_json_text(value: Any) -> Any:
    """Decode a JSON object or list stored as text; return anything else unchanged."""
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            pass
    return value


def _parse_optional(value: Any) -> Any:
    """Like ``parse_json_text``, but the text ``null`` means the field was not given."""
    if isinstance(value, str) and value.strip() == "null":
        return None
    return parse_json_text(value)


def _tagged_calls(message: dict[str, Any]) -> None:
    """Turn ``<tool_call>`` blocks into tool calls, keeping the text around them."""
    text = message["content"]
    calls = []
    for body in CALL_RE.findall(text):
        call = parse_json_text(body)
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            function = {"name": call["name"], "arguments": call.get("arguments")}
        else:
            function = {"name": None, "arguments": body}  # Kept, and marked as malformed.
        calls.append({"type": "function", "function": function})
    if calls:
        message["tool_calls"] = calls
        message["content"] = CALL_RE.sub("", text).strip() or None


def _split_responses(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Give every ``<tool_response>`` block its own message."""
    text = message["content"]
    blocks = RESPONSE_RE.findall(text)
    if not blocks or RESPONSE_RE.sub("", text).strip():
        return [message]
    return [{**message, "content": block} for block in blocks]


def _answer_order(calls: list[Any], answers: list[dict[str, Any]]) -> list[Any] | None:
    """Return the call each answer belongs to, or None when they do not pair up."""
    if len(calls) != len(answers):
        return None
    waiting, order = list(calls), []
    for answer in answers:
        name = answer.get("name")
        for call in waiting:
            function = call.get("function")
            if name is None or (isinstance(function, dict) and function.get("name") == name):
                break
        else:
            return None
        waiting.remove(call)
        order.append(call)
    return order


def _link_calls(messages: list[dict[str, Any]]) -> None:
    """Number calls that have no id, and link the answers that follow them.

    Answers are matched by tool name where they have one, otherwise by order, and only
    when there is exactly one for every call.
    """
    number, index = 0, 0
    while index < len(messages):
        calls: list[Any] = []
        while index < len(messages) and messages[index].get("tool_calls"):
            found = messages[index]["tool_calls"]
            if not isinstance(found, list) or not all(isinstance(c, dict) for c in found):
                return  # Reported as malformed later.
            calls += found
            index += 1
        answers = []
        while index < len(messages) and messages[index].get("role") == "tool":
            answers.append(messages[index])
            index += 1
        if not calls:
            index += not answers
            continue
        if any(call.get("id") for call in calls):
            continue
        for call in calls:
            number += 1
            call["id"] = f"call_{number}"
        if not any(answer.get("tool_call_id") for answer in answers):
            for call, answer in zip(_answer_order(calls, answers) or [], answers):
                answer["tool_call_id"] = call["id"]


def _results_sent_as_user(messages: list[dict[str, Any]]) -> None:
    """Correct tool results that were logged under the user role.

    This applies only when the record has no tool messages, every call is directly followed
    by one user message for each call, and at least one of those is a JSON object or list. A
    person's reply to an unanswered call must never be taken for a tool result.
    """
    if any(message.get("role") == "tool" for message in messages):
        return
    pairs: list[tuple[Any, dict[str, Any]]] = []
    for index, message in enumerate(messages):
        calls = message.get("tool_calls")
        if not calls:
            continue
        if not isinstance(calls, list):
            return
        following = messages[index + 1 : index + 1 + len(calls)]
        if not following and index == len(messages) - 1:
            break  # The run ends with this call.
        if len(following) != len(calls) or any(m.get("role") != "user" for m in following):
            return
        pairs += zip(calls, following)
    if not any(isinstance(parse_json_text(m.get("content")), (dict, list)) for _, m in pairs):
        return
    for call, message in pairs:
        message["role"] = "tool"
        if isinstance(call, dict) and call.get("id"):
            message["tool_call_id"] = call["id"]


def _message(message: Any, sharegpt: bool) -> Any:
    message = parse_json_text(message)
    if not isinstance(message, dict):
        return message
    message = dict(message)
    if sharegpt and "role" not in message and "from" in message:
        message["role"] = message.pop("from")
    if sharegpt and "content" not in message and "value" in message:
        message["content"] = message.pop("value")
    role = message.get("role")
    if isinstance(role, str):
        message["role"] = ROLE_ALIASES.get(role, role)
    if "content" not in message:  # SWE-agent keeps text in one of these two.
        for name in ("text", "system_prompt"):
            if isinstance(message.get(name), str):
                message["content"] = message.pop(name)
                break
    if "tool_calls" in message:
        message["tool_calls"] = _parse_optional(message["tool_calls"])
    call = parse_json_text(message.get("function_call"))
    if isinstance(call, dict) and not message.get("tool_calls"):
        message["tool_calls"] = [{"type": "function", "function": call}]
        del message["function_call"]
    answered = message.get("tool_call_ids")
    if isinstance(answered, list) and len(answered) == 1 and "tool_call_id" not in message:
        message["tool_call_id"] = answered[0]
        del message["tool_call_ids"]
    return message


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    """Return the record with its conversation under ``messages``.

    Records that already have a ``messages`` list of plain OpenAI messages come back equal.
    """
    row = dict(row)
    if "tools" in row:
        tools = _parse_optional(row["tools"])
        row["tools"] = [parse_json_text(t) for t in tools] if isinstance(tools, list) else tools
    if "messages" in row:
        field = "messages"
    else:
        field = next((name for name in ("trajectory", "conversations") if name in row), "")
        if not field:
            raise ValueError(
                "no conversation found under messages, trajectory, conversations, or steps; "
                + describe_fields(row)
            )
    messages = parse_json_text(row.pop(field))
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"'{field}' must be a non-empty list")

    sharegpt = field == "conversations"
    converted: list[Any] = []
    for item in messages:
        message = _message(item, sharegpt)
        if sharegpt and isinstance(message, dict) and isinstance(message.get("content"), str):
            if message.get("role") == "assistant" and not message.get("tool_calls"):
                _tagged_calls(message)
            elif message.get("role") == "tool":
                converted += _split_responses(message)
                continue
        converted.append(message)
    if all(isinstance(message, dict) for message in converted):
        _results_sent_as_user(converted)
        _link_calls(converted)
    row["messages"] = converted
    return row

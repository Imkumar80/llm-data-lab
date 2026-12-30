"""Pattern-based secret and PII scrubbing across raw, URL-encoded, and base64 text.

Detection is best effort. It does not find secrets with no recognizable shape,
other encodings, or base64 values wrapped over several lines.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections import Counter
from typing import Any
from urllib.parse import unquote, unquote_plus

from llm_data_lab.trajectories import SCRUB_MODES
from llm_data_lab.trajectories.schema import Trajectory, Verdict

MAX_DECODE_DEPTH = 3

_SECRET_NAME = (
    r"(?:api[_-]?key|passwd|password|pwd|private[_-]?key"
    r"|secret(?:[_-]?access)?(?:[_-]?key)?"
    r"|(?:access|auth|refresh|session|bearer|id)[_-]?token"
    r"|(?<![A-Za-z0-9_-])token)"
)

# Order matters: specific formats run before generic ones. When a pattern has a
# "secret" group, only that group is replaced. Lookaheads are bounded so that long
# unbroken text is scanned in linear time.
PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PRIVATE_KEY",
        re.compile(
            r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----.*?"
            r"(?:-----END [A-Z ]{0,40}PRIVATE KEY-----|\Z)",
            re.DOTALL,
        ),
    ),
    ("ANTHROPIC_KEY", re.compile(r"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_-]{16,}")),
    (
        "OPENAI_KEY",
        re.compile(
            r"(?<![A-Za-z0-9])sk-(?:(?:proj|svcacct|admin)-[A-Za-z0-9_-]{16,}|[A-Za-z0-9]{20,})"
        ),
    ),
    ("AWS_ACCESS_KEY", re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])")),
    (
        "GITHUB_TOKEN",
        re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    ),
    ("SLACK_TOKEN", re.compile(r"(?<![A-Za-z0-9])xox[abeprs]-[A-Za-z0-9-]{10,}")),
    ("GOOGLE_API_KEY", re.compile(r"(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{35}")),
    (
        "JWT",
        re.compile(
            r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        ),
    ),
    (
        "BEARER_TOKEN",
        re.compile(
            r"\bbearer\s+(?P<secret>(?=[A-Z._~+/%-]{0,256}\d)[A-Z0-9._~+/%-]{16,}=*)", re.IGNORECASE
        ),
    ),
    (
        "BASIC_AUTH",
        re.compile(
            r"\bauthorization\\?[\"']?\s*[:=]\s*\\?[\"']?basic\s+(?P<secret>[A-Z0-9+/_-]{6,}=*)",
            re.IGNORECASE,
        ),
    ),
    (
        "URL_PASSWORD",
        re.compile(r"://[^\s:/@\"'<>]{1,256}:(?P<secret>[^\s/@\"'<>\[\]]{1,256})@"),
    ),
    (
        "GENERIC_SECRET",
        re.compile(
            _SECRET_NAME + r"\\?[\"']?\s*[:=]\s*\\?[\"']?"
            r"(?P<secret>(?=[^\s\"'&,;<>{}()\[\]\\\d]{0,256}\d)[^\s\"'&,;<>{}()\[\]\\]{8,})"
            # Code such as token=self.make_token2(...) is a call, not a value.
            r"(?![^\s\"'&,;<>{}()\[\]\\]|\()",
            re.IGNORECASE,
        ),
    ),
    (
        "EMAIL",
        re.compile(
            # The name needs a letter or digit: "+@app.route" is a decorator in a diff.
            r"(?<![A-Za-z0-9._%+-])(?!git@)(?=[._%+-]{0,64}[A-Za-z0-9])[A-Za-z0-9._%+-]{1,64}@"
            r"(?:[A-Za-z0-9-]{1,63}\.)+"
            r"(?!(?:png|jpe?g|gif|svg|webp)\b)[A-Za-z]{2,24}(?![A-Za-z0-9])"
        ),
    ),
    (
        # Needs a leading "+" or the usual separators, so plain numbers are left alone.
        "PHONE",
        re.compile(
            r"(?<![\w.+-])(?:"
            r"\+(?!0|\d{4}-\d{2}-\d{2})\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d(?:[ .-]?\d){6,12}"
            r"|(?:\(\d{3}\) ?|\d{3}[-.])\d{3}[-.]\d{4}"
            r")(?![\w-]|\.\d)"
        ),
    ),
)

SENSITIVE_KEY_RE = re.compile(r"(?:.*[_-])?" + _SECRET_NAME, re.IGNORECASE)
URL_SEGMENT_RE = re.compile(r"[^\s\"'<>\\&?=#;,()/]+")
PERCENT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{12,}={0,2}(?![A-Za-z0-9+/=_-])")


def _marker(kind: str) -> str:
    return f"[REDACTED:{kind}]"


def _scrub_raw(text: str, found: Counter[str]) -> str:
    for kind, pattern in PATTERNS:

        def replace(match: re.Match[str], kind: str = kind) -> str:
            found[kind] += 1
            if "secret" not in match.re.groupindex:
                return _marker(kind)
            start, end = (offset - match.start() for offset in match.span("secret"))
            whole = match.group()
            return whole[:start] + _marker(kind) + whole[end:]

        text = pattern.sub(replace, text)
    return text


def _decode_base64(token: str) -> str | None:
    body = token.rstrip("=").replace("-", "+").replace("_", "/")
    if len(body) % 4 == 1:  # Cannot be complete base64; tolerate a truncated value.
        body = body[:-1]
    try:
        decoded = base64.b64decode(body + "=" * (-len(body) % 4), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None
    return decoded


def _first_kind(decoded: str, depth: int) -> str | None:
    found: Counter[str] = Counter()
    _scrub(decoded, found, depth + 1)
    return next(iter(found), None)


def _scrub(text: str, found: Counter[str], depth: int = 0) -> str:
    text = _scrub_raw(text, found)
    if depth >= MAX_DECODE_DEPTH:
        return text

    def replace_url(match: re.Match[str]) -> str:
        segment = match.group()
        if not PERCENT_RE.search(segment):
            return segment
        for decoded in dict.fromkeys((unquote(segment), unquote_plus(segment))):
            kind = _first_kind(decoded, depth)
            if kind:
                found[kind] += 1
                return _marker(kind)
        return segment

    def scrub_base64_token(token: str) -> str:
        decoded = _decode_base64(token)
        kind = _first_kind(decoded, depth) if decoded else None
        if kind:
            found[kind] += 1
            return _marker(kind)
        return token

    def replace_base64(match: re.Match[str]) -> str:
        token = match.group()
        scrubbed = scrub_base64_token(token)
        if scrubbed == token and "/" in token:
            # The slash may be a path separator in front of an encoded value.
            return "/".join(
                scrub_base64_token(part) if len(part) >= 12 else part for part in token.split("/")
            )
        return scrubbed

    if "%" in text:
        text = URL_SEGMENT_RE.sub(replace_url, text)
    return BASE64_RE.sub(replace_base64, text)


def scrub_text(text: str) -> tuple[str, Counter[str]]:
    """Return redacted text and the number of findings by type."""
    found: Counter[str] = Counter()
    return _scrub(text, found), found


def _scrub_value(value: Any, found: Counter[str]) -> Any:
    if isinstance(value, str):
        return _scrub(value, found)
    if isinstance(value, list):
        return [_scrub_value(item, found) for item in value]
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            new_key = base_key = _scrub(key, found) if isinstance(key, str) else key
            suffix = 2
            while new_key in result:  # Two redacted keys may collide; keep both values.
                new_key = f"{base_key}#{suffix}"
                suffix += 1
            scrubbed = _scrub_value(item, found)
            if (
                isinstance(item, str)
                and scrubbed == item
                and len(item) >= 8
                and not any(character.isspace() for character in item)
                and not item.startswith("[REDACTED:")
                and isinstance(key, str)
                and SENSITIVE_KEY_RE.fullmatch(key)
            ):
                found["GENERIC_SECRET"] += 1
                scrubbed = _marker("GENERIC_SECRET")
            result[new_key] = scrubbed
        return result
    return value


def _scrubbed_copy(trajectory: Trajectory) -> tuple[Trajectory, Counter[str]]:
    found: Counter[str] = Counter()

    def text(value: str | None) -> str | None:
        return None if value is None else _scrub(value, found)

    result = trajectory.model_copy(deep=True)
    for step in result.steps:
        step.content = text(step.content)
        step.thinking = text(step.thinking)
        for call in step.tool_calls:
            call.arguments = _scrub_value(call.arguments, found)
            call.raw_arguments = text(call.raw_arguments)
    result.extra = _scrub_value(result.extra, found)
    return result, found


def scrub_trajectory(
    trajectory: Trajectory, mode: str = "redact"
) -> tuple[Trajectory, Counter[str]]:
    """Scrub step text, tool arguments, and ``extra``; identifiers are not scanned.

    ``quarantine`` flags the trajectory but leaves the original text in place.
    """
    if mode not in SCRUB_MODES:
        raise ValueError(f"scrub mode must be one of {', '.join(SCRUB_MODES)}")
    if mode == "off":
        return trajectory, Counter()
    redacted, found = _scrubbed_copy(trajectory)
    if mode == "redact":
        return redacted, found
    if found:
        trajectory = trajectory.model_copy(deep=True)
        trajectory.signals.has_secret_leak = True
        trajectory.verdict = Verdict.VOID
        trajectory.rejection_reasons = [
            *trajectory.rejection_reasons,
            *(f"secret_leak:{kind}" for kind in sorted(found)),
        ]
    return trajectory, found

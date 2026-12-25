import base64
import time
from urllib.parse import quote

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("blake3")

from llm_data_lab.trajectories.schema import Step, ToolCall, Trajectory
from llm_data_lab.trajectories.scrubber import scrub_text, scrub_trajectory

# Assembled at runtime so that repository secret scanners do not flag this file.
SECRETS = {
    "OPENAI_KEY": "sk-" + "proj-FAKEKEY1234567890abcdef",
    "ANTHROPIC_KEY": "sk-" + "ant-api03-FAKEKEY1234567890",
    "AWS_ACCESS_KEY": "AKIA" + "FAKEFAKEFAKE1234",
    "GITHUB_TOKEN": "ghp_" + "FAKE1234567890abcdefFAKE",
    "SLACK_TOKEN": "xoxb-" + "123456789012-FAKEFAKE",
    "GOOGLE_API_KEY": "AIza" + "FAKE1234567890abcdefFAKE1234567890a",
    "JWT": "eyJ" + "hbGciOiJIUzI1NiJ9.eyJzdWIiOiJmYWtlIn0.FAKEsignature123",
    "BEARER_TOKEN": "Bearer " + "fake1234567890abcdef",
    "PRIVATE_KEY": "-----BEGIN RSA " + "PRIVATE KEY-----\nFAKE\n-----END RSA PRIVATE KEY-----",
    "GENERIC_SECRET": "api_key=" + "fakevalue12345",
    "EMAIL": "jane.doe@example.com",
    "PHONE": "+1 415-555-0123",
}


def b64(text):
    return base64.b64encode(text.encode()).decode()


ENCODERS = {
    "raw": lambda text: text,
    "url": lambda text: quote(text, safe=""),
    "url_all_bytes": lambda text: "".join(f"%{byte:02X}" for byte in text.encode()),
    "base64": b64,
    "base64_unpadded": lambda text: b64(text).rstrip("="),
    "base64url": lambda text: base64.urlsafe_b64encode(text.encode()).decode(),
    "base64_then_url": lambda text: quote(b64(text), safe=""),
}


@pytest.mark.parametrize("encoding", ENCODERS)
@pytest.mark.parametrize("kind", SECRETS)
def test_secrets_are_redacted_in_every_encoding(kind, encoding):
    encoded = ENCODERS[encoding](SECRETS[kind])
    scrubbed, found = scrub_text(f"before {encoded} after")
    assert found[kind] >= 1
    assert f"[REDACTED:{kind}]" in scrubbed
    assert encoded not in scrubbed
    assert scrubbed.startswith("before ") and scrubbed.endswith(" after")
    if encoding != "raw":
        assert scrubbed == f"before [REDACTED:{kind}] after"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("https://x.test/?to=a%40example.com&page=2", "https://x.test/?to=[REDACTED:EMAIL]&page=2"),
        (f"https://x.test/v/{b64('a@example.com')}", "https://x.test/v/[REDACTED:EMAIL]"),
        ("postgres://app:hunter2@db/prod", "postgres://app:[REDACTED:URL_PASSWORD]@db/prod"),
        ('{"password": "hunter2pass"}', '{"password": "[REDACTED:GENERIC_SECRET]"}'),
        (r'{\"password\": \"hunter2pass\"}', r'{\"password\": \"[REDACTED:GENERIC_SECRET]\"}'),
        ("AWS_SECRET_ACCESS_KEY=fake1234/abc", "AWS_SECRET_ACCESS_KEY=[REDACTED:GENERIC_SECRET]"),
        ("Call (415) 555-0123.", "Call [REDACTED:PHONE]."),
    ],
)
def test_redaction_keeps_surrounding_text(text, expected):
    assert scrub_text(text)[0] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Python 3.12.8 released on 2024-12-03 at 18:46:00.",
        "commit 3be985a1f0c4d2b7e6a5948372615049382716af",
        "id 550e8400-e29b-41d4-a716-446655440000",
        "Order 1234567890 shipped; 192.168.100.200 port 8080",
        "+2025-10-24 18:46 added line",
        "git clone git@github.com:owner/repo.git",
        "icon@2x.png and task-management-system-overview-2024",
        "max_tokens: 4096000000 and next_page_token=abc123456",
        "password = getpass()",
        "The bearer responsibilities are documented here",
        "src/llm_data_lab/trajectories/schema.py",
        "100%25 of https://example.com/a%20b?q=c%2Fd",
        b64("just an ordinary sentence"),
        "ಕನ್ನಡ ಪಠ್ಯ — ordinary Unicode",
    ],
)
def test_ordinary_text_is_unchanged(text):
    assert scrub_text(text) == (text, {})


def trajectory_with_secrets():
    key = SECRETS["OPENAI_KEY"]
    return Trajectory(
        trajectory_id="t",
        source="s",
        verdict="GENUINE_PASS",
        reward=1.0,
        steps=[
            Step(
                idx=0,
                role="assistant",
                content=key,
                thinking=key,
                tool_calls=[
                    ToolCall(id="a", name="n", arguments={"deep": [{"x": key}], key: 1, "n": 2}),
                    ToolCall(id="b", name="n", valid_schema=False, raw_arguments="{bad " + key),
                    ToolCall(id="c", name="n", arguments={"password": "correcthorse"}),
                ],
            )
        ],
        extra={"notes": key},
    )


def test_redact_covers_every_text_field_without_mutating_input():
    original = trajectory_with_secrets()
    before = original.model_dump_json()
    redacted, found = scrub_trajectory(original, "redact")
    dumped = redacted.model_dump_json()
    assert "FAKEKEY" not in dumped and "correcthorse" not in dumped
    assert found == {"OPENAI_KEY": 6, "GENERIC_SECRET": 1}
    assert redacted.steps[0].tool_calls[0].arguments["n"] == 2
    assert (redacted.verdict.value, redacted.reward) == ("GENUINE_PASS", 1.0)
    assert not redacted.signals.has_secret_leak
    assert original.model_dump_json() == before


def test_colliding_redacted_keys_keep_both_values():
    trajectory = Trajectory(
        trajectory_id="t", source="s", extra={"a@example.com": 1, "b@example.com": 2}
    )
    assert sorted(scrub_trajectory(trajectory)[0].extra.values()) == [1, 2]


def test_quarantine_flags_and_voids_only_affected_trajectories():
    flagged, _ = scrub_trajectory(trajectory_with_secrets(), "quarantine")
    assert (flagged.verdict.value, flagged.reward) == ("VOID", None)
    assert flagged.signals.has_secret_leak
    assert flagged.rejection_reasons == ["secret_leak:GENERIC_SECRET", "secret_leak:OPENAI_KEY"]

    clean = Trajectory(trajectory_id="t", source="s", verdict="GENUINE_PASS", reward=1.0)
    assert scrub_trajectory(clean, "quarantine") == (clean, {})


def test_off_changes_nothing_and_unknown_mode_is_rejected():
    original = trajectory_with_secrets()
    assert scrub_trajectory(original, "off") == (original, {})
    with pytest.raises(ValueError, match="scrub mode"):
        scrub_trajectory(original, "typo")


@pytest.mark.parametrize("unit", ["a", "a.", "a-", "1-", "%41", "a/", "sk-", "eyJ", "token=", "://a:"])
def test_long_unbroken_text_is_scanned_in_reasonable_time(unit):
    started = time.perf_counter()
    scrub_text(unit * (200_000 // len(unit)))
    assert time.perf_counter() - started < 10

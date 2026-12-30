# Canonical Trajectory Schema & Export Contract

## 1. Six-State Verdict Machine
| Verdict | Trainable? | `reward` Invariant | Meaning |
| :--- | :--- | :--- | :--- |
| `GENUINE_PASS` | Yes (SFT positive / DPO chosen) | `float \| None` | Agent genuinely solved the task with valid tool use. |
| `GENUINE_FAIL` | Yes (DPO/KTO rejected only) | `float \| None` | Environment worked, but agent failed (bad reasoning/args/loop). |
| `PENDING` | No (Quarantined) | **Must be `None`** | Not yet evaluated or ratified. |
| `VOID` | No (Quarantined) | **Must be `None`** | Schema-broken, undeclared tool call, secret leak, or reward hack. |
| `INFRA` | No (Quarantined) | **Must be `None`** | Environment fault: CAPTCHA, HTTP 429/5xx, sandbox crash, timeout. |
| `STALE` | No (Quarantined) | **Must be `None`** | Outdated task/test version (e.g., imported from Nacra). |

## 2. Pydantic v2 Data Models (`src/llm_data_lab/trajectories/schema.py`)
```python
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator

QUARANTINED_VERDICTS = frozenset({"PENDING", "VOID", "INFRA", "STALE"})

class Verdict(str, Enum):  # StrEnum needs Python 3.11; the project supports 3.10
    GENUINE_PASS = "GENUINE_PASS"
    GENUINE_FAIL = "GENUINE_FAIL"
    PENDING = "PENDING"
    VOID = "VOID"
    INFRA = "INFRA"
    STALE = "STALE"

class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    valid_schema: bool = True
    raw_arguments: str | None = None  # original text when arguments are not a JSON object

class Step(BaseModel):
    idx: int
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    thinking: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    loss_mask: int = 1  # 1 = compute loss, 0 = mask out (tool/user/system/trimmed)
    latency_ms: int | None = None

class TrajectorySignals(BaseModel):
    schema_valid: bool = True
    tool_compliant: bool = True
    has_env_error: bool = False
    has_secret_leak: bool = False
    has_recovery: bool = False
    last_result_is_env_error: bool = False
    turn_count: int = 0  # number of non-system steps
    action_skeleton_hash: str = ""

class Trajectory(BaseModel):
    trajectory_id: str
    source: str
    task_hash: str = ""  # empty when there is no user text
    declared_tools: list[str] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    verdict: Verdict = Verdict.PENDING
    reward: float | None = None
    signals: TrajectorySignals = Field(default_factory=TrajectorySignals)
    rejection_reasons: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_quarantine_reward_none(self) -> "Trajectory":
        if self.verdict.value in QUARANTINED_VERDICTS:
            self.reward = None
        return self
```

The implementation also enforces the reward invariant when a field is reassigned or a model is copied.

## 3. Deterministic Hashing Rules (BLAKE3)
- **`task_hash`:** Take the first step with `role == "user"`, strip leading/trailing whitespace, collapse internal whitespace runs to a single space, lowercase, and compute `blake3(normalized_text.encode("utf-8")).hexdigest()[:32]`.
- **`action_skeleton_hash`:** Concatenate `task_hash` + `"|"` + the canonical JSON (sorted keys, no extra whitespace) of the ordered list of `[name, arguments]` for every tool call, and compute `blake3(...).hexdigest()[:32]`. Malformed arguments contribute `[name, null, raw_arguments]`. Names alone would make different runs look identical.
- Hashes are computed after scrubbing, so they can be recomputed from the catalog and are never derived from a redacted secret.
- An empty `task_hash` means "unknown task". Such trajectories must never be grouped with each other.

### Structural dedup constraint (Phase 2)
Only trajectories with the same verdict may be compared. Comparing across verdicts would let `shortest_passing` delete the `GENUINE_FAIL` runs needed for DPO pairs.

Structural dedup also skips trajectories whose task is ambiguous: an empty `task_hash`, or a prompt containing a redaction.

### Signal definitions
- `schema_valid`: every tool call has a name and arguments that are a JSON object.
- `tool_compliant`: every call uses a declared tool and is answered by a later observation with the same id, and every observation answers a call. When the source declares no tools, the name check is skipped.
- `has_env_error`: a tool observation matches an HTTP 429/5xx, CAPTCHA, or timeout pattern.
- `has_recovery`: with environment errors, every one of them is followed by a success of the same tool with the same arguments. Without any, a failed tool observation is followed by a later successful one.
- `last_result_is_env_error`: the last tool observation of the run is an environment error, even if the agent replies after it. An error counts only when it starts within the first 200 characters of an observation.
- `has_secret_leak`: set only by the scrubber's `quarantine` mode.
- `turn_count`: number of non-system steps.

## 4. Parquet Storage Schema
Store `steps`, `declared_tools`, `rejection_reasons`, and `extra` as JSON-encoded UTF-8 strings (or Arrow struct/list columns) alongside top-level scalar columns (`trajectory_id`, `source`, `task_hash`, `verdict`, `reward`, `schema_valid`, `tool_compliant`, `has_env_error`, `has_secret_leak`, `has_recovery`, `last_result_is_env_error`, `turn_count`, `action_skeleton_hash`) so DuckDB can filter scalar columns in sub-millisecond scans without deserializing full trajectories.

## 5. Training Export Contracts
- **TRL SFT (`sft_trl`):**
  - Emits `messages` list (`role`, `content`, optional `tool_calls`, optional `tool_call_id`) and `tools` list (when present), ready for `TRL SFTTrainer` with `SFTConfig(assistant_only_loss=True)`.
  - Also emits `loss_masks` list (per-step 0/1) in metadata or sidecar column for custom collators.
- **TRL DPO (`dpo_pairs`):**
  - Groups trajectories by `task_hash`.
  - Pairs highest-ranked `GENUINE_PASS` as `chosen` with `GENUINE_FAIL` as `rejected` (with shared initial `prompt` messages).
  - Never includes `INFRA`, `VOID`, `STALE`, or `PENDING` as `rejected`.

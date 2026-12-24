"""Curation config and deterministic CEL quarantine rules."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from llm_data_lab.trajectories.schema import (
    QUARANTINED_VERDICTS,
    Trajectory,
    TrajectorySignals,
    Verdict,
)

CATALOG_NAME = "curated.parquet"
REPORT_NAME = "audit_report.json"


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class Rule(_Config):
    name: str = Field(min_length=1)
    cel: str
    set_verdict: Verdict

    @field_validator("set_verdict")
    @classmethod
    def _must_quarantine(cls, value: Verdict) -> Verdict:
        if value not in QUARANTINED_VERDICTS:
            raise ValueError("set_verdict must be PENDING, VOID, INFRA, or STALE")
        return value


class Rules(_Config):
    quarantine_if: list[Rule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> Rules:
        if len({rule.name for rule in self.quarantine_if}) != len(self.quarantine_if):
            raise ValueError("rule names must be unique")
        return self


class DedupConfig(_Config):
    mode: Literal["exact", "structural"]
    keep: Literal["shortest_passing", "highest_reward", "first"] = "shortest_passing"


class SurgeryConfig(_Config):
    mask_tool_observations: bool = True
    trim_identical_retries: bool = False
    strip_thinking: bool = False


class _Target(_Config):
    out: str

    @field_validator("out")
    @classmethod
    def _plain_file_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:parquet|jsonl)", value):
            raise ValueError("out must be a plain file name ending in .parquet or .jsonl")
        return value


class SFTTarget(_Target):
    format: Literal["sft_trl"]
    include_verdicts: list[Literal["GENUINE_PASS"]] = Field(
        default_factory=lambda: ["GENUINE_PASS"], min_length=1
    )


class DPOTarget(_Target):
    format: Literal["dpo_pairs"]
    chosen: Literal["GENUINE_PASS"] = "GENUINE_PASS"
    rejected: Literal["GENUINE_FAIL"] = "GENUINE_FAIL"


class ExportConfig(_Config):
    split_by: Literal["task_hash"] = "task_hash"
    val_ratio: float = Field(default=0.1, ge=0, lt=1)
    seed: int = 42
    targets: list[SFTTarget | DPOTarget] = Field(default_factory=list)

    def file_names(self, target: SFTTarget | DPOTarget) -> dict[str, str]:
        """Map split names to output file names; one "all" file when not splitting."""
        if not self.val_ratio:
            return {"all": target.out}
        stem, _, suffix = target.out.rpartition(".")
        return {split: f"{stem}.{split}.{suffix}" for split in ("train", "val")}

    @model_validator(mode="after")
    def _distinct_outputs(self) -> ExportConfig:
        names = [name for target in self.targets for name in self.file_names(target).values()]
        names = [name.lower() for name in (*names, CATALOG_NAME, REPORT_NAME)]
        if len(set(names)) != len(names):
            raise ValueError(f"output names must be distinct and not {CATALOG_NAME}")
        return self


class CurateConfig(_Config):
    version: Literal[1]
    rules: Rules = Field(default_factory=Rules)
    dedup: DedupConfig | None = None
    surgery: SurgeryConfig = Field(default_factory=SurgeryConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)


def load_config(path: str | Path) -> CurateConfig:
    """Read and validate a YAML config, naming every invalid setting."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        # The full YAML error quotes the file, which may be a trace passed by mistake.
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}" if mark else ""
        raise ValueError(f"{path}: invalid YAML{location}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: config must be a mapping")
    try:
        return CurateConfig.model_validate(data)
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "config"
            message = (
                "unknown key"
                if error["type"] == "extra_forbidden"
                else error["msg"].removeprefix("Value error, ")
            )
            problems.append(f"{location}: {message}")
        raise ValueError(f"{path}: {'; '.join(dict.fromkeys(problems))}") from None


_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_LOCAL_RE = re.compile(r"\.\s*(?:all|exists|exists_one|map|filter)\(\s*(\w+)\s*,")


def _context(trajectory: Trajectory) -> dict[str, Any]:
    context = trajectory.model_dump()
    context["verdict"] = trajectory.verdict.value
    return context


class RuleEngine:
    """Compiles each rule once and applies them to trajectories."""

    def __init__(self, rules: list[Rule]) -> None:
        self.rules = rules
        self.hits: Counter[str] = Counter({rule.name: 0 for rule in rules})
        self._programs = [self._compile(rule) for rule in rules]

    @staticmethod
    def _compile(rule: Rule) -> Any:
        try:
            import cel
        except ModuleNotFoundError:
            if sys.version_info < (3, 11):
                raise ValueError(
                    "CEL rules need Python 3.11 or newer; the CEL library does not support "
                    "this version. Remove rules.quarantine_if or use a newer Python"
                ) from None
            raise
        where = f"rule {rule.name!r}"
        try:
            program = cel.compile(rule.cel)
        except ValueError as exc:
            detail = str(exc).splitlines()[0].partition(" expecting ")[0]
            raise ValueError(f"{where}: invalid CEL: {detail}") from None

        # Catch misspelled names now instead of part-way through a catalog.
        code = _STRING_RE.sub('""', rule.cel)
        unknown = set(program.variables()) - set(Trajectory.model_fields)
        unknown -= set(_LOCAL_RE.findall(code))
        unknown |= {
            f"signals.{name}"
            for name in re.findall(r"\bsignals\s*\.\s*(\w+)", code)
            if name not in TrajectorySignals.model_fields
        }
        if unknown:
            raise ValueError(f"{where}: unknown field {', '.join(sorted(unknown))}")
        try:
            result = program.execute(_context(Trajectory(trajectory_id="", source="")))
        except RuntimeError:
            raise ValueError(f"{where}: unknown function") from None
        except Exception:
            return program  # Depends on data, such as comparing a null reward.
        if not isinstance(result, bool):
            raise ValueError(f"{where}: expression must return true or false")
        return program

    def apply(self, trajectory: Trajectory, record_number: int) -> Trajectory:
        """Quarantine a trajectory if any rule matches.

        Every rule sees the original trajectory. All matching names are recorded
        and the first match sets the verdict.
        """
        if not self.rules:
            return trajectory
        context = _context(trajectory)
        matched = []
        for rule, program in zip(self.rules, self._programs):
            try:
                result = program.execute(context)
            except Exception as exc:
                raise ValueError(
                    f"Record {record_number}: rule {rule.name!r} could not be evaluated "
                    f"({type(exc).__name__}); guard optional values, for example "
                    "'reward != null && reward < 0.5'"
                ) from None
            if not isinstance(result, bool):
                raise ValueError(
                    f"Record {record_number}: rule {rule.name!r} must return true or false"
                )
            if result:
                matched.append(rule)
                self.hits[rule.name] += 1
        if not matched:
            return trajectory
        reasons = [*trajectory.rejection_reasons, *(rule.name for rule in matched)]
        return trajectory.model_copy(
            update={
                "verdict": matched[0].set_verdict,  # The schema clears the reward.
                "rejection_reasons": list(dict.fromkeys(reasons)),
            }
        )

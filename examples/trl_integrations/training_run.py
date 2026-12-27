"""Checkpoints, resuming, validation loss, and a run record, shared by sft.py and dpo.py."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

RECORD = "run_manifest.json"
METRICS = "metrics.jsonl"
PACKAGES = ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "tokenizers")
# Only needed to resume. The adapter in a checkpoint is usable without them.
RESUME_FILES = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt")
# May differ when a run is resumed.
_NOT_SETTINGS = ("resume",)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _git(*command: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).parent), *command],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def step_options(args: Any) -> dict[str, Any]:
    """Save (and validate) at evenly spaced points; the last one is the end of training."""
    if not args.checkpoints:
        return {"save_strategy": "no"}
    share = 1 / args.checkpoints
    options: dict[str, Any] = {"save_strategy": "steps", "save_steps": share}
    if args.checkpoints == 1:
        options = {"save_strategy": "no"}
    if args.val_prepared is not None:
        options |= {
            "eval_strategy": "steps",
            "eval_steps": share if args.checkpoints > 1 else 0.999,
            "eval_on_start": True,
            "per_device_eval_batch_size": args.batch_size,
        }
    return options


def last_complete_checkpoint(output: Path) -> Path | None:
    """Find the newest checkpoint that can be resumed, ignoring half-written ones."""
    usable = []
    for folder in output.glob("checkpoint-*"):
        # trainer_state.json is written last.
        if all((folder / name).exists() for name in ("trainer_state.json", "optimizer.pt")):
            try:
                json.loads((folder / "trainer_state.json").read_text(encoding="utf-8"))
            except ValueError:
                continue
            usable.append(folder)
    return max(usable, key=lambda folder: int(folder.name.split("-")[1]), default=None)


class _Recorder(TrainerCallback):
    """Append metrics as they arrive and keep resume files only in the newest checkpoint."""

    def __init__(self, output: Path) -> None:
        self.output = output

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any) -> None:
        with (self.output / METRICS).open("a", encoding="utf-8") as stream:
            row = {"step": state.global_step, "time": round(time.time(), 1), **(logs or {})}
            stream.write(json.dumps(row) + "\n")

    def on_save(self, args: Any, state: Any, control: Any, **_: Any) -> None:
        # Called once the new checkpoint is complete, so an interrupted save loses nothing.
        for folder in self.output.glob("checkpoint-*"):
            if folder.name != f"checkpoint-{state.global_step}":
                for name in RESUME_FILES:
                    (folder / name).unlink(missing_ok=True)


def start_record(args: Any) -> dict[str, Any]:
    """Create or check the run record. A finished or different run is never overwritten."""
    output: Path = args.output_dir
    settings = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in sorted(vars(args).items()) if name not in _NOT_SETTINGS
    }
    files = [args.prepared, args.val_prepared]
    record = {
        "settings": settings,
        "data_sha256": {str(path): _sha256(path) for path in files if path is not None},
        "git_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "packages": _versions(),
        "sessions": [],
        "finished": False,
    }
    path = output / RECORD
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not args.resume:
            state = "a finished run; use another --output-dir"
            if not previous["finished"]:
                state = "an unfinished run; add --resume to continue it"
            raise SystemExit(f"{output} holds {state}")
        for name in ("settings", "data_sha256"):
            if previous[name] != record[name]:
                raise SystemExit(f"{output} was started with different {name}")
        if previous["finished"]:
            print(f"{output} is already finished; nothing to do")
            raise SystemExit(0)
        record["sessions"] = previous["sessions"]
    elif output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} is not empty and has no {RECORD}")
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _trim_metrics(path: Path, step: int) -> None:
    """Drop metrics logged after the checkpoint that training continues from."""
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        kept = [line for line in lines if line.endswith("}") and json.loads(line)["step"] <= step]
        path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")


def train_and_record(trainer: Any, args: Any, record: dict[str, Any], counts: dict) -> None:
    """Train or resume, save the final model, and complete the run record."""
    import torch

    output: Path = args.output_dir
    checkpoint = last_complete_checkpoint(output) if args.resume else None
    step = int(checkpoint.name.split("-")[1]) if checkpoint else 0
    _trim_metrics(output / METRICS, step)
    trainer.add_callback(_Recorder(output))
    session = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from_step": step}
    record["rows"] = counts
    record["sessions"].append(session)
    path = output / RECORD
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if checkpoint:
        print(f"Resuming from {checkpoint}")
        trainer.args.eval_on_start = False  # Already measured at this checkpoint.
    if torch.cuda.is_available():
        # Under WSL a full GPU spills into system memory; free unused blocks before that.
        torch.cuda.set_per_process_memory_fraction(0.9)
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    trainer.save_model(str(output))
    trainer.save_state()
    session["seconds"] = round(time.perf_counter() - started, 1)
    if torch.cuda.is_available():
        session["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        session["reserved_gpu_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
    record["steps"] = trainer.state.global_step
    record["finished"] = True
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

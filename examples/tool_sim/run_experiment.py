"""Run the whole experiment as a resumable queue: generate, build arms, train, evaluate, compare.

    tmux new -d -s night 'python examples/tool_sim/run_experiment.py --root /data/run1 ...'

Run the same command again to continue. A stage starts only when the stages it needs have
finished. A stage that runs too long or shows no progress is stopped. A failed stage is tried once
more, from its last checkpoint; after that, work that does not depend on it still runs. Finished
stages are kept in ``ROOT/stages/*.json`` and every event in ``ROOT/queue.log``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRL = HERE.parent / "trl_integrations"
SFT_ARMS = ("raw", "raw_part", "passes", "passes_part", "curated", "curated_long")
ARMS = ("base", *SFT_ARMS, "curated_dpo")
TRIES = 2
# Minutes, by the first word of the stage name. --time-limit changes them.
TIME_LIMITS = {"generate": 150, "arms": 30, "train": 240, "eval": 30, "compare": 15}


@dataclass
class Stage:
    name: str
    command: list[str]
    output: Path  # Must exist afterwards.
    needs: list[str] = field(default_factory=list)
    gpu: bool = True


def build_stages(args: argparse.Namespace) -> list[Stage]:
    root: Path = args.root
    python = sys.executable
    model = ["--model", args.model, "--revision", args.revision]
    traces, data = root / "traces.jsonl", root / "data"

    def simulate(output: Path, split: str, tasks: int, attempts: int, *extra: str) -> list[str]:
        final = ["--final-test"] if split == "test" else []
        return [python, str(HERE / "run_sim.py"), *model, "--split", split, "--limit", str(tasks),
                "--attempts", str(attempts), "--output", str(output), "--retry-infra",
                *final, *extra]

    stages = [
        Stage("generate", simulate(traces, "train", args.train_tasks, args.attempts,
                                   "--temperature", str(args.temperature), "--fault-every", "3"),
              traces),
        Stage("arms", [python, str(HERE / "make_arms.py"), "--traces", str(traces), *model,
                       "--config", str(HERE / "curate.yaml"), "--val-tasks", str(args.val_tasks),
                       "--max-length", str(args.max_length), "--output", str(data)],
              data / "arms.json", ["generate"], gpu=False),
    ]
    files = {name: data / f"{name}.jsonl" for name in SFT_ARMS[:4]}
    files["curated"] = files["curated_long"] = data / "curated" / "sft_trl.parquet"

    def evaluate(name: str, where: str, adapter: Path | None, needs: list[str], tasks: int,
                 *extra: str) -> Stage:
        output = root / where / f"{name}.jsonl"
        command = simulate(output, args.eval_split, tasks, args.eval_attempts,
                           "--temperature", str(args.eval_temperature), "--seed", "7", *extra)
        if adapter is not None:
            command += ["--adapter", str(adapter)]
        return Stage(f"{where.replace('/', '-')}-{name}", command, output, needs)

    def compare(where: str, suffix: str = "", reference: str = "curated") -> Stage:
        return Stage(f"compare-{where}{suffix}", ["compare", where, reference],
                     root / f"results-{where}{suffix if reference != 'curated' else ''}", gpu=False)

    faults = ["--fault-every", "1"]
    curves: list[Stage] = []
    with_faults: list[Stage] = [evaluate("base", "eval-faults", None, [], args.eval_tasks, *faults)]
    stages.append(evaluate("base", "eval", None, [], args.eval_tasks))
    # Every arm of one seed is trained and evaluated before the next seed starts.
    for seed in args.seeds:
        adapters = {arm: args.checkpoints_root / arm / f"seed-{seed}" for arm in ARMS[1:]}
        common = [*model, "--resume", "--seed", str(seed), "--max-length", str(args.max_length)]
        for arm in SFT_ARMS:
            command = [
                python, str(TRL / "sft.py"), "--prepared", str(files[arm]),
                "--output-dir", str(adapters[arm]), *common, "--epochs", str(args.epochs),
                "--learning-rate", str(args.learning_rate), "--batch-size", str(args.batch_size),
                "--gradient-accumulation-steps", str(args.accumulation),
            ]
            if arm.startswith("raw"):
                command.append("--train-on-tool-outputs")
            # curated_long takes as many steps as passes; adjust() reads the number.
            needs = ["arms", *([f"train-passes-{seed}"] if arm == "curated_long" else [])]
            stages.append(Stage(f"train-{arm}-{seed}", command,
                                adapters[arm] / "adapter_model.safetensors", needs))
        command = [
            python, str(TRL / "dpo.py"), "--prepared", str(data / "curated" / "dpo_pairs.parquet"),
            "--adapter", str(adapters["curated"]), "--output-dir", str(adapters["curated_dpo"]),
            *common, "--epochs", str(args.dpo_epochs),
            "--learning-rate", str(args.dpo_learning_rate),
            "--batch-size", str(args.dpo_batch_size),
            "--gradient-accumulation-steps", str(args.dpo_accumulation),
        ]
        stages.append(Stage(f"train-curated_dpo-{seed}", command,
                            adapters["curated_dpo"] / "adapter_model.safetensors",
                            [f"train-curated-{seed}"]))
        for arm, adapter in adapters.items():
            needs = [f"train-{arm}-{seed}"]
            name = f"{arm}-{seed}"
            stages.append(evaluate(name, "eval", adapter, needs, args.eval_tasks))
            with_faults.append(
                evaluate(name, "eval-faults", adapter, needs, args.eval_tasks, *faults)
            )
        for share in (25, 50, 75):
            for arm in ("raw", "curated"):
                stage = evaluate(f"{arm}-{seed}-{share}", "eval-curve", adapters[arm],
                                 [f"train-{arm}-{seed}"], 50, "--task-seed", "11")
                curves.append(stage)
        # After every seed, so that a later stop still leaves a table.
        stages.append(compare("eval", f"-{seed}" if seed != args.seeds[-1] else ""))
    stages.append(compare("eval", "-long", "curated_long"))
    if args.extras:
        stages += [*with_faults, compare("eval-faults"), *curves]
    return stages


class Queue:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args, self.root = args, args.root
        (self.root / "stages").mkdir(parents=True, exist_ok=True)
        (self.root / "logs").mkdir(exist_ok=True)

    def say(self, text: str) -> None:
        line = f"- {time.strftime('%H:%M', time.localtime())} {text}"
        print(line, flush=True)
        for path in (self.root / "queue.log", self.args.log):
            if path:
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")

    def low_disk(self) -> str | None:
        for limit in self.args.min_free:
            path, _, gigabytes = limit.rpartition("=")
            try:
                free = shutil.disk_usage(path).free / 1e9
            except OSError as exc:
                return f"{path} cannot be read ({type(exc).__name__})"
            if free < float(gigabytes):
                return f"{path} has {free:.0f} GB free, below {gigabytes}"
        return None

    def wait_for_gpu(self) -> None:
        """Wait while anyone else uses the GPU. Nothing of ours runs between stages."""
        waiting = False
        while True:
            try:
                used = int(subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=True, timeout=60,
                ).stdout.split()[0])
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
                self.say(f"waiting: nvidia-smi failed ({type(exc).__name__})")
                time.sleep(60)
                continue
            if used < self.args.gpu_free_below:
                return
            if not waiting:
                self.say(f"waiting: another program uses {used} MiB of GPU memory")
                waiting = True
            time.sleep(60)

    def compare_command(
        self, where: str, output: Path, reference: str = "curated"
    ) -> list[str] | None:
        """Compare whatever finished, so one failed arm does not cost the whole table."""
        folder = self.root / where
        done = {
            path.stem: path for path in sorted(folder.glob("*.jsonl"))
            if (self.root / "stages" / f"{where}-{path.stem}.json").exists()
        }
        # Use the seeds that every arm finished; if there are none, the arms of the first seed.
        full = [seed for seed in self.args.seeds
                if all(f"{arm}-{seed}" in done for arm in ARMS[1:])]
        seeds = full or self.args.seeds[:1]
        self.say(f"comparing {where} for seeds {seeds}{'' if full else ' (some arms are missing)'}")
        groups: dict[str, list[str]] = {"base": [str(done["base"])]} if "base" in done else {}
        for arm in ARMS[1:]:
            if files := [str(done[f"{arm}-{s}"]) for s in seeds if f"{arm}-{s}" in done]:
                groups[arm] = files
        if len(groups) < 2 or reference not in groups:
            return None
        command = [sys.executable, str(HERE / "compare.py"), "--reference", reference,
                   "--output", str(output)]
        for arm in ARMS:
            if arm in groups:
                command += ["--arm", f"{arm}={','.join(groups[arm])}"]
        return command + (["--final-test"] if self.args.eval_split == "test" else [])

    def adjust(self, stage: Stage) -> list[str] | None:
        """Fill in what is only known once earlier stages have finished."""
        command = list(stage.command)
        if command[0] == "compare":
            return self.compare_command(command[1], stage.output, command[2])
        if "eval-curve" in stage.name:
            place = command.index("--adapter") + 1
            share, folder = int(stage.name.rpartition("-")[2]), Path(command[place])
            total = json.loads((folder / "run_manifest.json").read_text())["steps"]
            saved = [int(p.name.split("-")[1]) for p in folder.glob("checkpoint-*")]
            nearest = min(saved, key=lambda step: (abs(step - total * share / 100), step))
            command[place] = str(folder / f"checkpoint-{nearest}")
        if stage.name.startswith("train-"):
            dpo = stage.name.startswith("train-curated_dpo")
            name, file = ("val_pairs", "dpo_pairs") if dpo else ("val_sft", "sft_trl")
            counts = json.loads((self.root / "data" / "arms.json").read_text())
            if counts["validation"][name]["rows"] > counts["validation"][name][
                "rows_dropped_for_length"
            ]:
                val = self.root / "data" / "curated_val" / f"{file}.parquet"
                command += ["--val-prepared", str(val)]
        if stage.name.startswith("train-curated_long-"):
            passes = stage.output.parents[2] / "passes" / stage.output.parent.name
            steps = json.loads((passes / "run_manifest.json").read_text())["steps"]
            command += ["--max-steps", str(steps)]
        return command

    def alarm(self, stage: Stage, log: Path, started: float) -> str | None:
        """Say why a running stage must be stopped: it takes too long or writes nothing new."""
        limits = TIME_LIMITS | {
            name: float(minutes) for name, _, minutes in
            (item.partition("=") for item in self.args.time_limit)
        }
        limit = limits.get(stage.name.partition("-")[0])
        now = time.time()
        if limit is not None and now - started > limit * 60:
            return f"still running after {limit:g} minutes"
        last = max([started, *(path.stat().st_mtime for path in (log, stage.output)
                               if path.is_file())])
        if now - last > self.args.stall_minutes * 60:
            return f"no progress for {self.args.stall_minutes:g} minutes"
        return None

    def stop(self, process: subprocess.Popen) -> bool:
        """Stop our own job. A job stuck in the GPU driver may not end at all."""
        for end, patience in ((process.terminate, 30), (process.kill, 60)):
            end()
            try:
                process.wait(patience)
                return True
            except subprocess.TimeoutExpired:
                continue
        return False

    def run_once(self, stage: Stage, command: list[str], log: Path) -> int | str:
        """Return the exit status, or the reason why the whole queue has to stop."""
        started = time.time()
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"$ {' '.join(command)}\n")
            stream.flush()
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            while process.poll() is None:
                time.sleep(2)
                if process.poll() is not None:
                    break
                problem, reason = self.low_disk(), self.alarm(stage, log, started)
                if (problem or reason) and not self.stop(process):
                    return f"{problem or reason}, and process {process.pid} does not end"
                if problem:
                    return problem
                if reason:
                    self.say(f"ALARM {stage.name}: {reason}; stopped")
                    break
        return process.returncode

    def warn_about_infra(self, stage: Stage) -> None:
        """Harness errors that survived every retry would count as failures of the model."""
        if stage.output.suffix == ".jsonl":
            last = {}
            with stage.output.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    last[row["task_id"], row["attempt"]] = row["verdict"]
            if count := sum(verdict == "INFRA" for verdict in last.values()):
                self.say(f"WARNING {stage.name}: {count} attempts are still harness errors")

    def run(self, stages: list[Stage]) -> bool:
        finished: set[str] = set()
        for stage in stages:
            marker = self.root / "stages" / f"{stage.name}.json"
            digest = hashlib.sha256(json.dumps(stage.command).encode()).hexdigest()
            if marker.exists():
                if json.loads(marker.read_text())["digest"] != digest and stage.gpu:
                    raise SystemExit(f"{stage.name} was finished with a different command")
                if stage.command[0] != "compare":
                    finished.add(stage.name)
                    continue
            missing = [name for name in stage.needs if name not in finished]
            if missing:
                self.say(f"SKIPPED {stage.name}: needs {', '.join(missing)}")
                continue
            for attempt in range(1, TRIES + 1):
                problem = self.low_disk()
                if problem:
                    self.say(f"STOPPED before {stage.name}: {problem}")
                    return False
                if stage.gpu:
                    self.wait_for_gpu()
                try:
                    command = self.adjust(stage)
                except (OSError, ValueError, KeyError) as exc:
                    self.say(f"FAILED {stage.name} before starting: {type(exc).__name__}: {exc}")
                    continue
                if command is None:
                    self.say(f"SKIPPED {stage.name}: not enough finished arms")
                    break
                started = time.time()
                log = self.root / "logs" / f"{stage.name}.log"
                status = self.run_once(stage, command, log)
                minutes = (time.time() - started) / 60
                if isinstance(status, str):
                    self.say(f"STOPPED {stage.name}: {status}")
                    return False
                if status == 0 and stage.output.exists():
                    marker.write_text(json.dumps(
                        {"digest": digest, "command": command, "minutes": round(minutes, 2),
                         "tries": attempt}, indent=2) + "\n")
                    self.say(f"done {stage.name} (exit 0, {minutes:.1f} min, try {attempt})")
                    self.warn_about_infra(stage)
                    finished.add(stage.name)
                    break
                self.say(f"FAILED {stage.name} (exit {status}, try {attempt} of {TRIES}), see {log}")
        self.say("queue finished" if len(finished) == len(stages) else "queue finished with gaps")
        return len(finished) == len(stages)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True, help="traces, data, results, and logs")
    parser.add_argument("--checkpoints-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--train-tasks", type=int, required=True)
    parser.add_argument("--val-tasks", type=int, required=True,
                        help="train tasks set aside for the validation loss")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7, help="for training traces")
    parser.add_argument("--eval-temperature", type=float, default=0.7)
    parser.add_argument("--eval-split", choices=["dev", "test"], default="dev")
    parser.add_argument("--eval-tasks", type=int, default=200)
    parser.add_argument("--eval-attempts", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--dpo-epochs", type=float, default=3)
    parser.add_argument("--dpo-learning-rate", type=float, default=2e-5)
    parser.add_argument("--dpo-batch-size", type=int, default=1,
                        help="pairs; each needs the memory of about four SFT rows")
    parser.add_argument("--dpo-accumulation", type=int, default=8)
    parser.add_argument("--extras", action="store_true",
                        help="also evaluate with faults on and at 25/50/75%% of training")
    parser.add_argument("--min-free", nargs="*", default=[], metavar="PATH=GB",
                        help="stop when a disk has less space than this")
    parser.add_argument("--gpu-free-below", type=int, default=2000, metavar="MIB",
                        help="wait while other programs use more GPU memory than this")
    parser.add_argument("--stall-minutes", type=float, default=10,
                        help="stop a stage that writes nothing to its log or output for this long")
    parser.add_argument("--time-limit", nargs="*", default=[], metavar="KIND=MINUTES",
                        help=f"longest time for one stage; default: {TIME_LIMITS}")
    parser.add_argument("--log", type=Path, help="also append events to this file")
    args = parser.parse_args()
    os.environ["PYTHONUNBUFFERED"] = "1"
    if not Queue(args).run(build_stages(args)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

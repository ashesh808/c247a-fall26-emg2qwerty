"""Shared Hydra configuration and execution for the experiment runners."""

import argparse
import json
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TransformOverrides = Mapping[str, bool | int | float | None]


@dataclass(frozen=True)
class Experiment:
    name: str
    user: str = "single_user"
    transforms: str = "log_spectrogram"
    overrides: TransformOverrides = field(default_factory=dict)


@dataclass(frozen=True)
class RunOptions:
    data_dir: Path | None
    logs_dir: Path
    epochs: int
    accelerator: str
    dry_run: bool


def parse_args(description: str) -> tuple[list[str], RunOptions]:
    """Parse the same training settings for standalone phases and the suite."""
    models = sorted(
        path.stem
        for path in (ROOT / "config" / "model").glob("*.yaml")
        if path.stat().st_size > 0
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--model",
        action="append",
        choices=models,
        required=True,
        help="Hydra model configuration name. Repeat to run multiple models.",
    )
    parser.add_argument(
        "--data-dir", type=Path, help="Recording directory. Defaults to data/."
    )
    parser.add_argument(
        "--logs-dir", type=Path, default=ROOT / "logs", help="Parent log directory."
    )
    parser.add_argument("--epochs", type=int, default=40, help="Epochs per run.")
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without training."
    )
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    return list(dict.fromkeys(args.model)), RunOptions(
        data_dir=args.data_dir.resolve() if args.data_dir else None,
        logs_dir=args.logs_dir.resolve(),
        epochs=args.epochs,
        accelerator=args.accelerator,
        dry_run=args.dry_run,
    )


def check_existing_checkpoints() -> None:
    """Prevent train.py from resuming a previous run from root checkpoints."""
    # train.py checks the working directory for checkpoints even with
    # checkpoint=null, which only controls explicit checkpoint loading.
    if any((ROOT / "checkpoints").glob("*.ckpt")):
        raise SystemExit(
            f"Training would resume from a checkpoint in {ROOT / 'checkpoints'}. "
            "Use a workspace without root checkpoints for independent runs."
        )


def check_recordings(data_dir: Path, users: set[str]) -> None:
    """Check the union of all planned train, validation, and test sessions."""
    if not data_dir.is_dir():
        raise SystemExit(f"Recording directory {data_dir} does not exist.")

    from yaml import safe_load

    recordings = set()
    for user in users:
        config = ROOT / "config" / "user" / f"{user}.yaml"
        dataset = safe_load(config.read_text(encoding="utf-8"))["dataset"]
        for split in ("train", "val", "test"):
            recordings.update(
                f"{session['session']}.hdf5" for session in dataset[split]
            )
    missing = sorted(name for name in recordings if not (data_dir / name).is_file())
    if missing:
        raise SystemExit(
            f"Missing {len(missing)} required recordings in {data_dir}. "
            f"First missing file is {missing[0]}."
        )


def build_command(
    model: str, experiment: Experiment, output_dir: Path, options: RunOptions
) -> list[str]:
    """Build a fresh training command with the shared comparison settings."""
    dataset_override = (
        [f"dataset.root={json.dumps(str(options.data_dir), ensure_ascii=False)}"]
        if options.data_dir is not None
        else []
    )
    return [
        sys.executable,
        "-u",
        "-m",
        "emg2qwerty.train",
        f"user={experiment.user}",
        f"model={model}",
        f"transforms={experiment.transforms}",
        f"trainer.max_epochs={options.epochs}",
        f"trainer.accelerator={options.accelerator}",
        "batch_size=32",
        "seed=1501",
        "train=true",
        "checkpoint=null",
        "hydra.job.chdir=false",
        *dataset_override,
        *(f"{key}={json.dumps(value)}" for key, value in experiment.overrides.items()),
        f"hydra.run.dir={json.dumps(str(output_dir), ensure_ascii=False)}",
    ]


def run_experiment(
    phase: str,
    model: str,
    experiment: Experiment,
    run_dir: Path,
    options: RunOptions,
) -> None:
    """Run one training process, recording its console output and artifacts."""
    output_dir = run_dir / experiment.name
    command = build_command(model, experiment, output_dir, options)
    log_path = (
        output_dir / "results.txt"
        if phase == "baseline"
        else run_dir / f"{experiment.name}.console.log"
    )
    if options.dry_run:
        print(f"{shlex.join(command)} > {shlex.quote(str(log_path))} 2>&1")
        return

    print(f"\nStarting {experiment.name} ({model})", flush=True)
    print(f"Training log is {log_path}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(
            f"{experiment.name} ({model}) exited with code {result.returncode}. "
            f"See {log_path}."
        )
    print(f"Completed {experiment.name} ({model})", flush=True)


def run_phases(
    phases: Mapping[str, Sequence[Experiment]],
    models: Sequence[str],
    options: RunOptions,
    *,
    suite: bool = False,
) -> Path:
    """Run each model's phases in order and return the log root."""
    if not options.dry_run:
        check_existing_checkpoints()
        users = {experiment.user for runs in phases.values() for experiment in runs}
        check_recordings(options.data_dir or ROOT / "data", users)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    log_root = options.logs_dir / "suites" / timestamp if suite else options.logs_dir
    batch_name = "runs" if suite else timestamp
    print(f"Experiment log root is {log_root}", flush=True)
    for model in models:
        for phase, experiments in phases.items():
            run_dir = log_root / phase / model / batch_name
            if not options.dry_run:
                run_dir.mkdir(parents=True)
            for experiment in experiments:
                run_experiment(phase, model, experiment, run_dir, options)

    if not options.dry_run:
        print(
            f"\nCompleted all requested experiments. Logs are under {log_root}.",
            flush=True,
        )
    return log_root

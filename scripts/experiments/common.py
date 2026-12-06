"""Shared Hydra configuration and subprocess execution for Requirement B."""

import argparse
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast


ROOT = Path(__file__).resolve().parents[2]
TransformOverrides = Mapping[str, bool | int | float | None]


def parse_models(description: str) -> list[str]:
    """Read one or more --model flags and validate them against Hydra configs."""
    model_configs = ROOT / "config" / "model"
    available_models = sorted(path.stem for path in model_configs.glob("*.yaml"))
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--model",
        action="append",
        choices=available_models,
        required=True,
        help="Hydra model configuration name. Repeat to run multiple models.",
    )
    return cast(list[str], parser.parse_args().model)


def check_existing_checkpoints() -> None:
    """Prevent train.py from resuming a previous run from root checkpoints."""
    # train.py checks the working directory for checkpoints even with
    # checkpoint=null, which only controls explicit checkpoint loading.
    if any((ROOT / "checkpoints").glob("*.ckpt")):
        raise RuntimeError(
            f"Training would resume from a checkpoint in {ROOT / 'checkpoints'}. "
            "Move the checkpoints before starting this experiment phase."
        )


def build_command(
    model: str, overrides: TransformOverrides, output_dir: Path
) -> list[str]:
    """Build a fresh training command with the shared comparison settings."""
    # The augmented config defaults these optional transforms to off.
    # Hydra composes it anew for each subprocess, so only overrides are needed.
    return [
        sys.executable,
        "-u",
        "-m",
        "emg2qwerty.train",
        "user=single_user",
        f"model={model}",
        "transforms=augmented",
        "trainer.max_epochs=40",
        "batch_size=32",
        "seed=1501",
        "train=true",
        "checkpoint=null",
        "hydra.job.chdir=false",
        *(f"{key}={json.dumps(value)}" for key, value in overrides.items()),
        f"hydra.run.dir={json.dumps(str(output_dir), ensure_ascii=False)}",
    ]


def run_experiment(
    name: str, model: str, overrides: TransformOverrides, run_dir: Path
) -> None:
    """Run one training process, recording its console output and artifacts."""
    command = build_command(model, overrides, run_dir / name)
    log_path = run_dir / f"{name}.console.log"

    print(f"\nStarting {name} ({model})", flush=True)
    print(f"Training log: {log_path}", flush=True)
    with log_path.open("w") as log:
        # Fail fast so a partial phase is never reported as complete.
        subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(f"Completed {name} ({model})", flush=True)


def run_phase(
    phase: str, models: Sequence[str], experiments: Mapping[str, TransformOverrides]
) -> None:
    """Run the supplied experiments in order with separate results per model."""
    check_existing_checkpoints()

    for model in models:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = ROOT / "logs" / phase / model / timestamp
        run_dir.mkdir(parents=True)

        for name, overrides in experiments.items():
            run_experiment(name, model, overrides, run_dir)

        print(f"\nAll {phase} experiments completed for {model}. Results: {run_dir}")

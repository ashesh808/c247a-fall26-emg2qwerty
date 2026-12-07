"""Export Requirement D results for TDS, BiLSTM, or CNN–BiGRU training subsets.

From the repository root:
    python -m pip install matplotlib tensorboard pyyaml
    python scripts/generate_result/generate_training_efficiency.py
    python scripts/generate_result/generate_training_efficiency.py --model bilstm_ctc
    python scripts/generate_result/generate_training_efficiency.py --model cnn_bigru_ctc
"""

import argparse
import csv
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import yaml
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter
from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
    ScalarEvent,
)


matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "logs"
MODELS = {
    "tds_conv_ctc": ("TDS Conv-CTC", "emg2qwerty.lightning.TDSConvCTCModule"),
    "bilstm_ctc": ("BiLSTM-CTC", "emg2qwerty.lightning.BiLSTMCTCModule"),
    "cnn_bigru_ctc": ("CNN–BiGRU-CTC", "emg2qwerty.lightning.CNNBiGRUCTCModule"),
}
METRICS = ("CER", "IER", "DER", "SER", "loss")
SPLITS = ("val", "test")
COLORS = ("#6f5175", "#ba542e", "#287389", "#263343")


@dataclass
class Run:
    directory: Path
    config: dict
    sessions: set[tuple[int, str]]
    fit: dict[str, dict[int, ScalarEvent]]
    epochs: dict[int, int]
    best: ScalarEvent
    eval_step: int
    metrics: dict[str, float]

    @property
    def count(self) -> int:
        return len(self.sessions)

    @property
    def best_epoch(self) -> int:
        return self.epochs[self.best.step]


def read_scalars(directory: Path) -> dict[str, dict[int, ScalarEvent]]:
    """Combine TensorBoard event files, retaining the latest value per tag and step."""
    scalars: dict[str, dict[int, ScalarEvent]] = {}
    for path in sorted(directory.glob("lightning_logs/*/events.out.tfevents.*")):
        events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        for tag in events.Tags()["scalars"]:
            if tag != "epoch" and not tag.startswith(
                ("train/", "val/", "test/", "lr-")
            ):
                continue
            series = scalars.setdefault(tag, {})
            for event in events.Scalars(tag):
                previous = series.get(event.step)
                if previous is None or event.wall_time >= previous.wall_time:
                    series[event.step] = event
    return scalars


def read_run(directory: Path, model_target: str) -> Run:
    config = yaml.safe_load((directory / "hydra_configs" / "config.yaml").read_text())
    if config["module"]["_target_"] != model_target:
        raise ValueError(f"the saved encoder differs from {model_target}")
    if config["monitor_metric"] != "val/CER" or config["monitor_mode"] != "min":
        raise ValueError("the saved checkpoint monitor is not minimum validation CER")
    if (
        "Resuming training from checkpoint"
        in (directory / "emg2qwerty.log").read_text()
    ):
        raise ValueError("the run resumed from a prior checkpoint")

    sessions = {(item["user"], item["session"]) for item in config["dataset"]["train"]}
    scalars = read_scalars(directory)
    if not scalars.get("train/CER") or not scalars.get("test/CER"):
        raise ValueError("no completed training and standalone evaluation events")

    # Lightning writes epoch-end fit metrics at global_step - 1. The two
    # standalone evaluations of the restored checkpoint use global_step.
    fit_end = max(scalars["train/CER"])
    eval_step = max(scalars["test/CER"])
    if eval_step != fit_end + 1:
        raise ValueError("standalone evaluation did not follow the last fit step")
    fit = {
        tag: {step: event for step, event in series.items() if step <= fit_end}
        for tag, series in scalars.items()
        if tag.startswith(("train/", "val/", "lr-"))
    }
    epochs = {step: int(event.value) + 1 for step, event in scalars["epoch"].items()}
    validation = sorted(fit["val/CER"].values(), key=lambda event: event.step)
    if [epochs[event.step] for event in validation] != list(
        range(1, config["trainer"]["max_epochs"] + 1)
    ):
        raise ValueError("in-fit validation CER is missing one or more training epochs")
    if any(not math.isfinite(event.value) for event in validation):
        raise ValueError("in-fit validation CER contains non-finite values")
    best = min(validation, key=lambda event: event.value)

    metrics = {
        f"{split}/{metric}": scalars[f"{split}/{metric}"][eval_step].value
        for split in SPLITS
        for metric in METRICS
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("standalone evaluation contains non-finite metrics")
    if any(
        not math.isclose(fit[tag][best.step].value, value, rel_tol=1e-5, abs_tol=1e-7)
        for tag, value in metrics.items()
        if tag.startswith("val/")
    ):
        raise ValueError(
            "restored validation metrics disagree with the first CER minimum"
        )
    return Run(directory, config, sessions, fit, epochs, best, eval_step, metrics)


def settings_for_comparison(config: dict) -> dict:
    """Compare configuration contents while allowing a different training list."""
    return {
        **config,
        "dataset": {
            key: value for key, value in config["dataset"].items() if key != "train"
        },
    }


def source_id(run: Run) -> str:
    return Path(os.path.relpath(run.directory, LOGS)).as_posix()


def write_csvs(output: Path, runs: list[Run], reference: Run) -> None:
    tags = [f"{split}/{metric}" for split in SPLITS for metric in METRICS]
    metric_fields = [
        tag.replace("/", "_") + ("_pct" if not tag.endswith("/loss") else "")
        for tag in tags
    ]
    with (output / "checkpoint_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "source_run",
                "training_sessions",
                "training_fraction",
                "fit_epochs",
                "fit_optimizer_steps",
                "selected_epoch",
                "selected_checkpoint_step",
                *metric_fields,
                "val_CER_delta_vs_full_pp",
                "test_CER_delta_vs_full_pp",
            ]
        )
        for run in runs:
            writer.writerow(
                [
                    source_id(run),
                    run.count,
                    run.count / reference.count,
                    run.config["trainer"]["max_epochs"],
                    run.eval_step,
                    run.best_epoch,
                    run.best.step + 1,
                    *[run.metrics[tag] for tag in tags],
                    *[
                        run.metrics[f"{split}/CER"] - reference.metrics[f"{split}/CER"]
                        for split in SPLITS
                    ],
                ]
            )

    with (output / "training_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            ["source_run", "training_sessions", "tag", "step", "epoch", "value"]
        )
        for run in runs:
            for tag, series in sorted(run.fit.items()):
                for step, event in sorted(series.items()):
                    writer.writerow(
                        [
                            source_id(run),
                            run.count,
                            tag,
                            step,
                            run.epochs.get(step),
                            event.value,
                        ]
                    )


def write_figures(
    output: Path, model_label: str, runs: list[Run], reference: Run
) -> None:
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.axisbelow": True,
            "text.color": "#263343",
        }
    )

    fig, ax = plt.subplots(figsize=(8, 3.65), layout="constrained")
    counts = sorted({run.count for run in runs})
    for split, name, color, marker, style in (
        ("val", "Validation", "#167185", "o", "-"),
        ("test", "Test", "#b8482b", "D", "--"),
    ):
        label_offset = 8 if split == "val" else -9
        values = [run.metrics[f"{split}/CER"] for run in runs]
        ax.plot(
            [run.count for run in runs],
            values,
            linestyle=style if len(counts) == len(runs) else "none",
            linewidth=1.8,
            marker=marker,
            markersize=6,
            markerfacecolor="white",
            markeredgewidth=1.5,
            color=color,
            label=name,
        )
        if len(counts) == len(runs):
            for run, value in zip(runs, values):
                ax.annotate(
                    f"{value:.2f}",
                    (run.count, value),
                    xytext=(0, label_offset),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if label_offset > 0 else "top",
                    fontsize=9,
                    color=color,
                )
    ax.set_xticks(
        counts, [f"{count}\n{100 * count / reference.count:g}%" for count in counts]
    )
    ax.set(
        xlabel="Training sessions as count and share of the full split",
        ylabel="Character error rate (%)",
        ylim=(
            0,
            1.15 * max(run.metrics[f"{split}/CER"] for run in runs for split in SPLITS),
        ),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left", frameon=False, ncol=2)
    ax.set_title(
        f"{model_label} error by training set size", loc="left", fontweight="bold"
    )
    fig.savefig(figure_dir / "01_cer_vs_training_sessions.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    values = [event.value for run in runs for event in run.fit["val/CER"].values()]
    minimum, maximum = min(values), max(values)
    log_ticks = [
        tick
        for tick in (10, 20, 30, 50, 100, 200, 500, 1000, 2000)
        if minimum <= tick <= maximum
    ]
    # A log scale retains the late-epoch detail when fit values span decades.
    use_log = minimum > 0 and maximum >= minimum * 10
    for ax, by_step in zip(axes, (False, True)):
        for index, run in enumerate(runs):
            series = sorted(run.fit["val/CER"].values(), key=lambda event: event.step)
            domain = [
                point.step + 1 if by_step else run.epochs[point.step]
                for point in series
            ]
            color = COLORS[index % len(COLORS)]
            label = f"{run.count} sessions"
            if len(counts) < len(runs):
                label += f" ({run.directory.parent.name}/{run.directory.name})"
            ax.plot(domain, [point.value for point in series], label=label, color=color)
            ax.scatter(
                run.best.step + 1 if by_step else run.best_epoch,
                run.best.value,
                color=color,
                edgecolor="white",
                s=34,
                zorder=3,
            )
        ax.set(
            xlabel="Optimizer steps" if by_step else "Epoch",
            ylabel="Validation CER (%)",
        )
        if use_log:
            ax.set_yscale("log")
            ax.set_yticks(log_ticks)
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.set_ylabel("Validation CER (%) on log scale")
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(f"{model_label} validation learning curves", fontweight="bold")
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=min(4, len(runs)),
        frameon=False,
    )
    fig.savefig(figure_dir / "02_validation_cer_learning_curves.png", dpi=220)
    plt.close(fig)


def write_summary(
    output: Path, model_label: str, runs: list[Run], reference: Run, skipped: list[str]
) -> None:
    rows = [
        f"# {model_label} training data efficiency",
        "",
        "Requirement D varies the number of training sessions for one participant. "
        "The saved configurations share their validation and test sessions, model, "
        "decoder, epoch budget, batch size, and training seed "
        f"({reference.config['seed']}). "
        f"The {reference.count}-session reference comes from {source_id(reference)}.",
        "",
        "| Training sessions | Share | Selected epoch | Fit steps | "
        "Val. CER | Test CER |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in runs:
        rows.append(
            f"| {run.count} | {run.count / reference.count:.1%} | "
            f"{run.best_epoch} | {run.eval_step:,} | "
            f"{run.metrics['val/CER']:.2f}% | {run.metrics['test/CER']:.2f}% |"
        )
    rows += [
        "",
        "The standalone validation and test events evaluate the checkpoint that "
        "first attained the minimum validation CER. Epochs are numbered from 1. "
        "Fit steps are the total optimizer steps at the end of training.",
        "",
        "Larger splits have more training examples and more updates per epoch. "
        "The comparisons use a fixed epoch budget and one seed.",
        "",
        "## Figures and data",
        "",
        "- [CER by training sessions](figures/01_cer_vs_training_sessions.png)",
        "- Dots mark selected checkpoints in the "
        "[validation learning curves](figures/02_validation_cer_learning_curves.png).",
        "- [Checkpoint metrics](checkpoint_metrics.csv)",
        "- [In-fit TensorBoard scalars](training_metrics.csv)",
    ]
    if skipped:
        rows += ["", "## Input coverage", "", *[f"- {message}" for message in skipped]]
    (output / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, default="tds_conv_ctc")
    parser.add_argument(
        "--runs-dir", type=Path, help="Directory containing subset runs."
    )
    parser.add_argument(
        "--baseline-dir", type=Path, help="Full-training-set reference run."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to the model's results directory under requirement_d.",
    )
    args = parser.parse_args()
    if args.model == "tds_conv_ctc":
        # Support both the organized logs directory and the earlier flat layout.
        tds_logs = LOGS / "tds" if (LOGS / "tds").is_dir() else LOGS
        default_runs = tds_logs / "2026-12-06"
        default_baseline = tds_logs / "21-41-35"
    else:
        model_logs = LOGS / args.model.removesuffix("_ctc")
        default_runs = model_logs / "requirement_d" / args.model
        default_baseline = model_logs / "baseline" / args.model / "runs" / "full_data"
    runs_dir = args.runs_dir or default_runs
    baseline_dir = args.baseline_dir or default_baseline
    result_name = "cnn_bigru" if args.model == "cnn_bigru_ctc" else args.model
    output = args.output_dir or ROOT / "results" / result_name / "requirement_d"
    model_label, model_target = MODELS[args.model]
    try:
        reference = read_run(baseline_dir, model_target)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(
            f"Cannot read the full-data reference at {baseline_dir} ({error})."
        )

    settings = settings_for_comparison(reference.config)
    runs = []
    skipped = []
    for path in sorted(runs_dir.rglob("hydra_configs/config.yaml")):
        directory = path.parent.parent
        if directory.resolve() == baseline_dir.resolve():
            continue
        try:
            run = read_run(directory, model_target)
            if settings_for_comparison(run.config) != settings:
                raise ValueError(
                    "saved settings differ from the reference beyond training sessions"
                )
            if not run.sessions or not run.sessions <= reference.sessions:
                raise ValueError(
                    "training sessions are outside the reference training split"
                )
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
            message = f"Skipped {directory.name} ({error})."
            skipped.append(message)
            print(message, file=sys.stderr)
            continue
        runs.append(run)
    if not runs:
        parser.error(f"No comparable completed runs in {runs_dir}.")

    runs = sorted([*runs, reference], key=lambda run: (run.count, run.directory))
    output.mkdir(parents=True, exist_ok=True)
    write_csvs(output, runs, reference)
    write_figures(output, model_label, runs, reference)
    write_summary(output, model_label, runs, reference, skipped)
    print(f"Wrote {len(runs)} runs to {output}")


if __name__ == "__main__":
    main()

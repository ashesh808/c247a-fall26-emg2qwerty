"""Summarize the saved Requirement B preprocessing and augmentation experiments.

Install with: python -m pip install 'matplotlib>=3.7' tensorboard pyyaml
Run with: python scripts/generate_result/generate_requirement_b_results.py

The default run also exports a standalone report for a single baseline run.
Use --output-dir to write only the comparison, or set --baseline-output-dir
to export the baseline to a custom directory.
"""

import argparse
import ast
import csv
import math
import re
import sys
from collections import Counter
from collections.abc import Iterator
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
ERRORS = {"IER": "Insertion", "DER": "Deletion", "SER": "Substitution"}
METRICS = ("CER", *ERRORS, "loss")
SPLITS = {"val": "Validation", "test": "Test"}
EVAL_TAGS = tuple(f"{split}/{metric}" for split in SPLITS for metric in METRICS)
PHASES = {"baseline": "Baseline", "phase1": "Augmentation", "phase2": "Preprocessing"}
LABELS = {
    "baseline": "Baseline",
    "E1_channel_gain": "E1 Channel gain",
    "E2_gaussian_noise": "E2 Gaussian noise",
    "E3_gain_noise": "E3 Gain + noise",
    "E4_time_warp": "E4 Time warp",
    "E5_low_pass": "E5 Low-pass",
    "E6_low_pass_notch": "E6 Low-pass + notch",
}
RESULT_BLOCK = re.compile(
    r"^\{'val_metrics': .*?'best_checkpoint': [^\n]*\}", re.M | re.S
)
CHECKPOINT_NAME = re.compile(r"epoch=(\d+)-step=(\d+)")
CONTEXT_KEYS = (
    "module",
    "datamodule",
    "dataset",
    "decoder",
    "optimizer",
    "lr_scheduler",
    "seed",
    "batch_size",
    "monitor_metric",
)


@dataclass(frozen=True)
class Point:
    tag: str
    step: int
    epoch: int | None
    value: float


@dataclass
class Run:
    name: str
    phase: str
    directory: Path
    log: Path
    config: dict
    metrics: dict[str, float]
    checkpoint: str
    checkpoint_epoch: int | None
    checkpoint_step: int | None
    history: list[Point]
    label: str

    @property
    def epochs_logged(self) -> int:
        return sum(point.tag == "val/CER" for point in self.history)


def discover_runs(
    logs: Path, model: str, warnings: list[str]
) -> Iterator[tuple[str, str, Path, Path]]:
    for log in sorted(logs.glob(f"phase*/{model}/*/*.console.log")):
        directory = log.with_name(log.name.removesuffix(".console.log"))
        yield directory.name, log.parents[2].name, directory, log

    for log in sorted(logs.rglob("results.txt")):
        group = log.relative_to(logs).parts[0]
        # Suite baselines belong to their own cohort. Pass its root to --logs-dir.
        if group == "suites" or group.startswith("phase"):
            continue
        hydra = log.parent / "hydra_configs" / "hydra.yaml"
        if not hydra.is_file():
            continue
        try:
            choices = yaml.safe_load(hydra.read_text())["hydra"]["runtime"]["choices"]
            if not isinstance(choices, dict):
                raise ValueError("expected Hydra runtime choices")
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
            warnings.append(f"Skipped {log.relative_to(logs)} ({error}).")
            continue
        if (
            choices.get("model") == model
            and choices.get("transforms") == "log_spectrogram"
        ):
            yield "baseline", "baseline", log.parent, log


def read_history(directory: Path) -> list[Point]:
    """Read all in-fit scalars and keep their original TensorBoard steps."""
    scalars: dict[tuple[str, int], ScalarEvent] = {}
    for path in sorted(directory.glob("lightning_logs/*/events.out.tfevents.*")):
        events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
        for tag in events.Tags()["scalars"]:
            if not tag.startswith(("train/", "val/", "lr-")) and tag != "epoch":
                continue
            for event in events.Scalars(tag):
                key = (tag, event.step)
                if key not in scalars or event.wall_time >= scalars[key].wall_time:
                    scalars[key] = event

    # Lightning logs the separate best-checkpoint validation after all fit steps.
    last_fit_step = max(
        (step for tag, step in scalars if tag.startswith("train/")), default=-1
    )
    epochs = {
        step: int(event.value) + 1
        for (tag, step), event in scalars.items()
        if tag == "epoch"
    }
    return [
        Point(tag, step, epochs.get(step), event.value)
        for (tag, step), event in sorted(scalars.items())
        if tag != "epoch" and step <= last_fit_step
    ]


def read_run(name: str, phase: str, directory: Path, log: Path) -> Run:
    blocks = RESULT_BLOCK.findall(log.read_text(encoding="utf-8", errors="replace"))
    if not blocks:
        raise ValueError("missing final validation/test results")
    result = ast.literal_eval(blocks[-1])
    metrics = {
        tag: value
        for split in SPLITS
        for tag, value in result[f"{split}_metrics"][0].items()
    }
    if any(tag not in metrics or not math.isfinite(metrics[tag]) for tag in EVAL_TAGS):
        raise ValueError("missing or non-finite checkpoint metrics")
    checkpoint = Path(result["best_checkpoint"]).name
    match = CHECKPOINT_NAME.search(checkpoint)
    config_path = directory / "hydra_configs" / "config.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError("expected a saved Hydra configuration mapping")
    return Run(
        name,
        phase,
        directory,
        log,
        config,
        metrics,
        checkpoint,
        int(match[1]) + 1 if match else None,
        int(match[2]) if match else None,
        read_history(directory),
        LABELS.get(name, name.replace("_", " ")),
    )


def run_settings(run: Run) -> str:
    if not run.config and run.phase != "baseline":
        return "Configuration unavailable"
    settings = []
    parameters = (
        ("gain", "std", "Gain SD {:g}"),
        ("noise", "snr_db", "SNR {:g} dB"),
        ("time_warp", "max_rate", "Time warp ±{:.0%}"),
        ("bandpass", "low_hz", "High-pass {:g} Hz"),
        ("bandpass", "high_hz", "Low-pass {:g} Hz"),
        ("bandpass", "notch_hz", "Notch {:g} Hz"),
        ("bandpass", "notch_q", "Q {:g}"),
        ("zscore", "enabled", "Window z-score"),
    )
    for group, key, label in parameters:
        options = run.config.get(group, {})
        value = options.get(key)
        if (value or (key == "snr_db" and value is not None)) and (
            key != "notch_q" or options.get("notch_hz")
        ):
            settings.append(label.format(value))
    return ", ".join(settings) or "Stock log-spectrogram pipeline"


def delta(run: Run, baseline: Run, split: str) -> float:
    return run.metrics[f"{split}/CER"] - baseline.metrics[f"{split}/CER"]


def write_csvs(output: Path, logs: Path, runs: list[Run], baseline: Run | None) -> None:
    with (output / "checkpoint_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "run_id",
                "experiment",
                "phase",
                "settings",
                "seed",
                "batch_size",
                "configured_epochs",
                "logged_validation_epochs",
                "checkpoint",
                "checkpoint_epoch",
                "checkpoint_step",
                *[
                    tag.replace("/", "_")
                    + ("_pct" if not tag.endswith("/loss") else "")
                    for tag in EVAL_TAGS
                ],
                "val_CER_delta_pp",
                "test_CER_delta_pp",
                "source_log",
            ]
        )
        for run in runs:
            writer.writerow(
                [
                    run.directory.relative_to(logs).as_posix(),
                    run.label,
                    run.phase,
                    run_settings(run),
                    run.config.get("seed"),
                    run.config.get("batch_size"),
                    run.config.get("trainer", {}).get("max_epochs"),
                    run.epochs_logged,
                    run.checkpoint,
                    run.checkpoint_epoch,
                    run.checkpoint_step,
                    *[run.metrics[tag] for tag in EVAL_TAGS],
                    *[
                        delta(run, baseline, split) if baseline else ""
                        for split in SPLITS
                    ],
                    run.log.relative_to(logs).as_posix(),
                ]
            )

    with (output / "training_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["run_id", "experiment", "phase", "tag", "step", "epoch", "value", "unit"]
        )
        for run in runs:
            for point in run.history:
                unit = (
                    "percent"
                    if point.tag.rsplit("/", 1)[-1] in ("CER", *ERRORS)
                    else "unitless"
                )
                writer.writerow(
                    [
                        run.directory.relative_to(logs).as_posix(),
                        run.label,
                        run.phase,
                        point.tag,
                        point.step,
                        point.epoch,
                        point.value,
                        unit,
                    ]
                )


def save_figure(fig, output: Path, filename: str) -> str:
    fig.savefig(output / filename, dpi=200)
    plt.close(fig)
    return f"figures/{filename}"


def write_baseline(output: Path, logs: Path, model: str, run: Run) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_csvs(output, logs, [run], baseline=None)

    lines = [
        f"# {model} baseline results",
        "",
        f"The stock log-spectrogram pipeline achieved "
        f"**{run.metrics['val/CER']:.2f}% validation CER** and "
        f"**{run.metrics['test/CER']:.2f}% test CER**.",
        "",
        "## Run details",
        "",
        f"- Source log `{run.log.relative_to(logs).as_posix()}`.",
    ]
    if run.checkpoint_epoch is not None:
        lines.append(
            f"- Selected checkpoint at epoch {run.checkpoint_epoch} "
            f"and optimizer step {run.checkpoint_step}."
        )
    if run.config:
        dataset = run.config.get("dataset", {})
        counts = ", ".join(
            f"{len(dataset[split])} {label}"
            for split, label in (
                ("train", "training"),
                ("val", "validation"),
                ("test", "test"),
            )
            if split in dataset
        )
        if counts:
            lines.append(f"- Recording session counts were {counts}.")
        metadata = (
            ("Training seed", run.config.get("seed")),
            ("Batch size", run.config.get("batch_size")),
            ("Configured epochs", run.config.get("trainer", {}).get("max_epochs")),
        )
        lines.extend(
            f"- {label} was {value}." for label, value in metadata if value is not None
        )
    lines += [
        "",
        "## Data",
        "",
        "- Validation and test error rates and CTC loss. "
        "[Checkpoint metrics CSV](checkpoint_metrics.csv)",
        "- Scalars from training and validation during fitting. "
        "[Training metrics CSV](training_metrics.csv)",
    ]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def checkpoint_plots(
    output: Path, model: str, runs: list[Run], baseline: Run | None
) -> dict[str, str]:
    figures = {}
    split_colors = ("#006d77", "#ac4919")
    positions = range(len(runs))
    labels = [run.label for run in runs]
    height = max(4.4, 2.0 + 0.43 * len(runs))
    comparisons = [
        ("Checkpoint CER", "01_checkpoint_cer.png", "CER (%)", "CER", False),
        (
            "Checkpoint CTC loss",
            "04_checkpoint_ctc_loss.png",
            "CTC loss",
            "loss",
            False,
        ),
    ]
    if baseline:
        comparisons.insert(
            1,
            (
                "CER change from baseline",
                "02_cer_change_vs_baseline.png",
                "CER difference (percentage points, positive is worse)",
                "CER",
                True,
            ),
        )
    for title, filename, xlabel, metric, show_delta in comparisons:
        fig, ax = plt.subplots(figsize=(9.4, height), layout="constrained")
        fig.suptitle(f"{title} · {model}", x=0.02, ha="left", fontweight="bold")
        for (split, split_name), color, offset in zip(
            SPLITS.items(), split_colors, (-0.18, 0.18)
        ):
            values = [run.metrics[f"{split}/{metric}"] for run in runs]
            if show_delta and baseline:
                values = [delta(run, baseline, split) for run in runs]
            bars = ax.barh(
                [pos + offset for pos in positions],
                values,
                0.32,
                label=split_name,
                color=color,
            )
            fmt = "%+.2f" if show_delta else ("%.3f" if metric == "loss" else "%.2f")
            ax.bar_label(bars, fmt=fmt, padding=4, fontsize=9)
        ax.set(yticks=positions, yticklabels=labels, xlabel=xlabel)
        ax.invert_yaxis()
        ax.margins(x=0.14)
        ax.grid(axis="x", alpha=0.25)
        if show_delta:
            ax.axvline(0, color="#374151", linewidth=0.9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=False)
        figures[title] = save_figure(fig, output, filename)

    title = "Checkpoint character error breakdown"
    fig, axes = plt.subplots(
        1, 2, figsize=(12.0, height), sharey=True, layout="constrained"
    )
    fig.suptitle(f"{title} · {model}", x=0.02, ha="left", fontweight="bold")
    for ax, (split, split_name) in zip(axes, SPLITS.items()):
        left = [0.0] * len(runs)
        for (tag, label), color in zip(
            ERRORS.items(), ("#397691", "#ca8437", "#476a43")
        ):
            values = [run.metrics[f"{split}/{tag}"] for run in runs]
            ax.barh(positions, values, left=left, label=f"{label} ({tag})", color=color)
            left = [offset + value for offset, value in zip(left, values)]
        ax.set(
            title=split_name,
            xlabel="Character error rate (%)",
            yticks=positions,
            yticklabels=labels,
        )
        ax.set_xlim(
            0, 1.05 * max(run.metrics[f"{s}/CER"] for s in SPLITS for run in runs)
        )
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, legend_labels, loc="outside lower center", ncol=3, frameon=False
    )
    figures[title] = save_figure(fig, output, "03_checkpoint_error_breakdown.png")
    return figures


def history_plots(output: Path, model: str, runs: list[Run]) -> dict[str, str]:
    figures = {}
    runs = [run for run in runs if run.history]
    if not runs:
        return figures
    schedules = [
        [point for point in run.history if point.tag.startswith("lr-")] for run in runs
    ]
    shared_schedule = (
        len(schedules) > 1
        and bool(schedules[0])
        and all(schedule == schedules[0] for schedule in schedules[1:])
    )
    colors = (
        "#343a40",
        "#0072b2",
        "#c85200",
        "#008059",
        "#ac467e",
        "#4b5ab2",
        "#a17800",
    )
    curve_sets = [
        (
            "Character error rate by epoch",
            "05_cer_learning_curves.png",
            2,
            [
                ("train/CER", "Training", "epoch", "log"),
                ("val/CER", "Validation", "epoch", "log"),
            ],
        ),
        (
            "CTC loss and learning rate",
            "06_ctc_loss_and_learning_rate.png",
            3,
            [
                ("train/loss", "Sampled training loss", "step", "log"),
                ("val/loss", "Validation loss", "epoch", "log"),
                ("lr-*", "Learning rate", "step", "linear"),
            ],
        ),
        (
            "Character error components by epoch",
            "07_error_component_learning_curves.png",
            3,
            [
                (f"{split}/{tag}", f"{label} · {name}", "epoch", "symlog")
                for split, label in (("train", "Training"), ("val", "Validation"))
                for tag, name in ERRORS.items()
            ],
        ),
    ]
    for title, filename, cols, panels in curve_sets:
        rows = len(panels) // cols
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(5 * cols, 3.3 * rows + 1.15),
            layout="constrained",
            squeeze=False,
        )
        fig.suptitle(f"{title} · {model}", x=0.02, ha="left", fontweight="bold")
        for ax, (tag, subtitle, xfield, scale) in zip(axes.flat, panels):
            values = []
            plot_shared_schedule = tag == "lr-*" and shared_schedule
            for index, run in enumerate(runs):
                if plot_shared_schedule and index:
                    break
                points = [
                    point
                    for point in run.history
                    if (
                        point.tag.startswith("lr-")
                        if tag == "lr-*"
                        else point.tag == tag
                    )
                    and getattr(point, xfield) is not None
                ]
                if not points:
                    continue
                color = colors[index % len(colors)]
                values.extend(point.value for point in points)
                ax.plot(
                    [getattr(point, xfield) for point in points],
                    [point.value for point in points],
                    color=color,
                    label="_nolegend_" if plot_shared_schedule else run.label,
                    linewidth=1.65,
                    linestyle="--"
                    if run.phase == "baseline" and not plot_shared_schedule
                    else "-",
                )
                if tag == "val/CER" and run.checkpoint_epoch in [
                    point.epoch for point in points
                ]:
                    ax.scatter(
                        run.checkpoint_epoch,
                        run.metrics[tag],
                        color=color,
                        edgecolors="white",
                        linewidths=0.65,
                        s=34,
                        zorder=5,
                    )
            is_loss = tag.endswith("/loss")
            ylabel = "CTC loss" if is_loss else tag.split("/")[-1] + " (%)"
            if tag == "lr-*":
                ylabel = "Learning rate"
                ax.ticklabel_format(
                    axis="y", style="sci", scilimits=(-3, -3), useMathText=True
                )
                if plot_shared_schedule:
                    subtitle += " · shared by all runs"
            if scale == "log" and values and min(values) > 0:
                ax.set_yscale("log")
                ticks = [0.5, 1, 2, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000]
                ax.set_yticks(
                    [value for value in ticks if min(values) < value < max(values)]
                )
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ylabel += " (log scale)"
            if scale == "symlog":
                ax.set_yscale("symlog", linthresh=10)
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ylabel += " (symlog scale)"
            if tag == "val/CER":
                subtitle += " · dots mark selected checkpoints"
            ax.set(
                title=subtitle,
                xlabel="Epoch" if xfield == "epoch" else "Global training step",
                ylabel=ylabel,
            )
            ax.grid(alpha=0.25)
        legend = {
            label: handle
            for ax in axes.flat
            for handle, label in zip(*ax.get_legend_handles_labels())
        }
        if legend:
            fig.legend(
                legend.values(),
                legend,
                loc="outside lower center",
                ncol=min(4, len(legend)),
                frameon=False,
            )
        figures[title] = save_figure(fig, output, filename)
    return figures


def write_summary(
    output: Path,
    model: str,
    runs: list[Run],
    baseline: Run | None,
    figures: dict[str, str],
    warnings: list[str],
) -> None:
    ranked = sorted(runs, key=lambda run: run.metrics["val/CER"])
    best = ranked[0]
    phases = {run.phase for run in runs}
    coverage = list(warnings)
    lines = [
        f"# {model} Requirement B results",
        "",
        f"{len(runs)} completed runs ranked by validation character error rate (CER). "
        "Test scores evaluate the checkpoint selected by validation CER for each run.",
        "",
        f"**{best.label}** had the lowest validation CER "
        f"at {best.metrics['val/CER']:.2f}%. "
        f"Its test CER was {best.metrics['test/CER']:.2f}%.",
        "",
    ]
    for phase, heading in (("phase1", "Augmentation"), ("phase2", "Preprocessing")):
        best_phase = next((run for run in ranked if run.phase == phase), None)
        if best_phase:
            lines.append(
                f"- **{heading}.** {best_phase.label} led with "
                f"{best_phase.metrics['val/CER']:.2f}% validation CER "
                f"and {best_phase.metrics['test/CER']:.2f}% test CER."
            )
        else:
            coverage.append(
                f"The supplied logs contain zero completed {heading.lower()} runs."
            )
    if (
        baseline
        and len(runs) > 1
        and all(
            delta(run, baseline, split) > 0
            for run in runs
            if run is not baseline
            for split in SPLITS
        )
    ):
        lines.append("- All modifications had higher CER on both validation and test.")
    lines += [
        "",
        "## Checkpoint results",
        "",
        "| Rank | Experiment | Phase | Settings | Best epoch | "
        "Val CER | Test CER | Δ Val (pp) | Δ Test (pp) |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, run in enumerate(ranked, 1):
        row = [
            str(rank),
            run.label,
            PHASES.get(run.phase, run.phase),
            run_settings(run),
            str(run.checkpoint_epoch or "—"),
        ]
        row.extend(f"{run.metrics[f'{split}/CER']:.2f}%" for split in SPLITS)
        row.extend(
            f"{delta(run, baseline, split):+.2f}" if baseline else "—"
            for split in SPLITS
        )
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Figures", ""]
    lines += [
        f"- [{title}]({path})"
        for title, path in sorted(figures.items(), key=lambda item: item[1])
    ]
    lines += [
        "",
        "## Data and interpretation",
        "",
        "- CER, insertion, deletion and substitution error rates, CTC loss, and source "
        "log paths are in the [checkpoint metrics CSV](checkpoint_metrics.csv).",
        "- Training loss is sampled by global step. Epoch numbers start at 1. "
        "See the in-fit scalars in the [training metrics CSV](training_metrics.csv).",
        "- CER is the sum of the insertion, deletion and substitution rates. "
        "A positive CER change indicates a higher error rate than the baseline.",
    ]
    if baseline:
        notes = [
            "- The baseline includes stock band rotation, temporal jitter and "
            "SpecAugment."
        ]
        if "phase1" in phases:
            notes.append("Phase 1 adds training-only augmentations.")
        if "phase2" in phases:
            notes.append("Phase 2 filters all three splits.")
        lines.append(" ".join(notes))
        if baseline.config and all(
            run.config.get("seed") == baseline.config.get("seed") for run in runs
        ):
            users = {
                session["user"]
                for split in ("train", "val", "test")
                for session in baseline.config.get("dataset", {}).get(split, [])
            }
            if len(users) == 1:
                lines.append(
                    "- The comparison covers one participant and one training seed "
                    f"({baseline.config['seed']})."
                )
    if coverage:
        lines += [
            "",
            "## Input coverage",
            "",
            *[f"- {message}" for message in coverage],
        ]
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="tds_conv_ctc",
        choices=sorted(p.stem for p in (ROOT / "config/model").glob("*.yaml")),
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        help="Defaults to the model's log directory if present, then logs/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to results/<model>/requirement_b in the repository.",
    )
    parser.add_argument(
        "--baseline-output-dir",
        type=Path,
        help=(
            "Write the baseline export here. "
            "The default run uses results/<model>/baseline."
        ),
    )
    args = parser.parse_args()
    results_name = "cnn_bigru" if args.model == "cnn_bigru_ctc" else args.model
    model_results = ROOT / "results" / results_name
    logs_root = ROOT / "logs"
    log_subdir = {
        "bilstm_ctc": "bilstm",
        "cnn_bigru_ctc": "cnn_bigru",
        "tds_conv_ctc": "tds",
    }.get(args.model, "")
    model_logs = logs_root / log_subdir
    logs = args.logs_dir or (model_logs if model_logs.is_dir() else logs_root)
    output = args.output_dir or model_results / "requirement_b"
    warnings = []
    runs = []
    for source in discover_runs(logs, args.model, warnings):
        try:
            run = read_run(*source)
        except (
            KeyError,
            IndexError,
            OSError,
            SyntaxError,
            TypeError,
            ValueError,
            yaml.YAMLError,
        ) as error:
            warnings.append(f"Skipped {source[-1].relative_to(logs)} ({error}).")
            continue
        if not run.history:
            warnings.append(
                f"{run.label} has checkpoint metrics only. In-fit scalars are missing."
            )
        runs.append(run)
    if not runs:
        details = " ".join(warnings)
        parser.error(f"No complete runs for {args.model} under {logs}. {details}")

    runs.sort(
        key=lambda run: (run.phase != "baseline", run.phase, run.name, run.directory)
    )
    counts = Counter(run.label for run in runs)
    for run in runs:
        if counts[run.label] > 1:
            timestamp = (
                run.directory.name
                if run.phase == "baseline"
                else run.directory.parent.name
            )
            run.label = f"{run.label} ({timestamp})"
    baselines = [run for run in runs if run.phase == "baseline"]
    reference = baselines[0] if len(baselines) == 1 else None
    baseline_output = args.baseline_output_dir
    if baseline_output is None and args.output_dir is None and reference is not None:
        baseline_output = model_results / "baseline"
    if baseline_output is not None:
        if reference is None:
            parser.error("The baseline export requires a single reference run.")
        if baseline_output.resolve() == output.resolve():
            parser.error(
                "The baseline and Requirement B output directories must differ."
            )

    baseline = reference
    if baseline and any(
        not run.config
        or any(run.config.get(key) != baseline.config.get(key) for key in CONTEXT_KEYS)
        or run.config.get("trainer", {}).get("max_epochs")
        != baseline.config.get("trainer", {}).get("max_epochs")
        for run in runs
    ):
        baseline = None
        warnings.append(
            "Baseline differences require matching datasets and training settings."
        )
    elif not baseline:
        warnings.append(
            f"Found {len(baselines)} baseline runs. "
            "Baseline differences require a single reference run."
        )

    for message in warnings:
        print(message, file=sys.stderr)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "text.color": "#1f2937",
            "font.size": 10,
        }
    )
    figures = checkpoint_plots(figure_dir, args.model, runs, baseline)
    figures.update(history_plots(figure_dir, args.model, runs))
    write_csvs(output, logs, runs, baseline)
    write_summary(output, args.model, runs, baseline, figures, warnings)
    print(f"Wrote {len(runs)} runs and {len(figures)} figures to {output}")
    if baseline_output is not None and reference is not None:
        write_baseline(baseline_output, logs, args.model, reference)
        print(f"Wrote the baseline export to {baseline_output}")


if __name__ == "__main__":
    main()

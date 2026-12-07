"""Train the full-data baseline, Requirement B, and Requirement D in order.

From the repository root:
    python scripts/experiments/run_all_experiments.py --model tds_conv_ctc

Repeat --model to run the full suite for each selected model. Logs for a
suite share one directory under logs/suites/<timestamp>/.
"""

from typing import TYPE_CHECKING


if TYPE_CHECKING or __package__:
    from .common import Experiment, parse_args, run_phases
    from .run_data_aug import EXPERIMENTS as AUGMENTATION
    from .run_data_efficiency import EXPERIMENTS as EFFICIENCY
    from .run_data_preprocess import EXPERIMENTS as PREPROCESSING
else:
    from common import Experiment, parse_args, run_phases
    from run_data_aug import EXPERIMENTS as AUGMENTATION
    from run_data_efficiency import EXPERIMENTS as EFFICIENCY
    from run_data_preprocess import EXPERIMENTS as PREPROCESSING


def main() -> None:
    models, options = parse_args("Run the baseline and all experiment phases.")
    run_phases(
        {
            "baseline": (Experiment("full_data"),),
            "phase1": AUGMENTATION,
            "phase2": PREPROCESSING,
            "requirement_d": EFFICIENCY,
        },
        models,
        options,
        suite=True,
    )


if __name__ == "__main__":
    main()

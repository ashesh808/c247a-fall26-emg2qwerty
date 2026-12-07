"""Run Requirement D with 2, 4, and 8 training sessions.

From the repository root:
    python scripts/experiments/run_data_efficiency.py --model tds_conv_ctc

The subset presets share the full-data validation and test sessions. Use
run_all_experiments.py to train the 16-session baseline in the same suite.
Results are saved under logs/requirement_d/<model>/<timestamp>/.
"""

from typing import TYPE_CHECKING


if TYPE_CHECKING or __package__:
    from .common import Experiment, parse_args, run_phases
else:
    from common import Experiment, parse_args, run_phases


EXPERIMENTS = (
    Experiment("D1_eighth", user="single_user_eighth"),
    Experiment("D2_quarter", user="single_user_quarter"),
    Experiment("D3_half", user="single_user_half"),
)


def main() -> None:
    models, options = parse_args("Run Requirement D data-efficiency experiments.")
    run_phases({"requirement_d": EXPERIMENTS}, models, options)


if __name__ == "__main__":
    main()

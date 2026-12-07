"""Run Requirement B Phase 2 and compare CER across preprocessing settings.

From the repository root:
    python scripts/experiments/run_data_preprocess.py --model tds_conv_ctc

Repeat --model to run the same two experiments for another Hydra model.
Results are saved under logs/phase2/<model>/<timestamp>/.
"""

from typing import TYPE_CHECKING


if TYPE_CHECKING or __package__:
    from .common import Experiment, parse_args, run_phases
else:
    from common import Experiment, parse_args, run_phases


# De Luca et al. (2010) recommend a 20 Hz high-pass cutoff for general use
# and discuss a preferred low-pass cutoff of 400–450 Hz.
# https://doi.org/10.1016/j.jbiomech.2010.01.027
#
# The published emg2qwerty recordings already have a 40 Hz high-pass filter,
# so both experiments leave the optional high-pass stage disabled.
# https://arxiv.org/pdf/2410.20081#page=6
EXPERIMENTS = (
    # Apply additional low-pass filtering to the recorded sEMG signal.
    Experiment(
        "E5_low_pass", transforms="augmented", overrides={"bandpass.high_hz": 450}
    ),
    # Use the same low-pass cutoff and attenuate 60 Hz power-line interference.
    Experiment(
        "E6_low_pass_notch",
        transforms="augmented",
        overrides={
            "bandpass.high_hz": 450,
            "bandpass.notch_hz": 60,
            "bandpass.notch_q": 30,
        },
    ),
)


def main() -> None:
    """Run the two preprocessing settings in order for each selected model."""
    models, options = parse_args("Run Phase 2 data preprocessing experiments.")
    run_phases({"phase2": EXPERIMENTS}, models, options)


if __name__ == "__main__":
    main()

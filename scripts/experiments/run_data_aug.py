"""Run Requirement B Phase 1 and compare CER across augmentations and models.

From the repository root:
    python scripts/experiments/run_data_aug.py --model tds_conv_ctc

Repeat --model to run the same four experiments for another Hydra model.
Results are saved under logs/phase1/<model>/<timestamp>/.
"""

from typing import TYPE_CHECKING


if TYPE_CHECKING or __package__:
    from .common import Experiment, parse_args, run_phases
else:
    from common import Experiment, parse_args, run_phases


# Prior sEMG augmentation research motivates testing amplitude variation and
# additive noise. The gain standard deviation and SNR are project settings.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC7506981/
EXPERIMENTS = (
    # Simulate amplitude differences across electrodes and recording sessions.
    Experiment("E1_channel_gain", transforms="augmented", overrides={"gain.std": 0.1}),
    # Add Gaussian noise to each sample, scaled by its channel's signal power.
    Experiment(
        "E2_gaussian_noise", transforms="augmented", overrides={"noise.snr_db": 30}
    ),
    # Test whether gain and noise offer complementary benefits.
    Experiment(
        "E3_gain_noise",
        transforms="augmented",
        overrides={"gain.std": 0.1, "noise.snr_db": 30},
    ),
    # Limit local speed changes to 5% to keep the distortion small.
    Experiment(
        "E4_time_warp", transforms="augmented", overrides={"time_warp.max_rate": 0.05}
    ),
)


def main() -> None:
    """Run the four augmentation settings in order for each selected model."""
    models, options = parse_args("Run Phase 1 data augmentation experiments.")
    run_phases({"phase1": EXPERIMENTS}, models, options)


if __name__ == "__main__":
    main()

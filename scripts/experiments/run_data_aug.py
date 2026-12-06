"""Run Requirement B Phase 1 and compare CER across augmentations and models.

From the repository root:
    python scripts/experiments/run_data_aug.py --model tds_conv_ctc

Repeat --model to run the same four experiments for another Hydra model.
Results are saved under logs/phase1/<model>/<timestamp>/.
"""

from typing import TYPE_CHECKING


if TYPE_CHECKING or __package__:
    from .common import parse_models, run_phase
else:
    from common import parse_models, run_phase


# Prior sEMG augmentation research motivates testing amplitude variation and
# additive noise. The gain standard deviation and SNR are project settings.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC7506981/
EXPERIMENTS: dict[str, dict[str, int | float]] = {
    # Simulate amplitude differences across electrodes and recording sessions.
    "E1_channel_gain": {"gain.std": 0.1},
    # Add Gaussian noise to each sample, scaled by its channel's signal power.
    "E2_gaussian_noise": {"noise.snr_db": 30},
    # Test whether gain and noise offer complementary benefits.
    "E3_gain_noise": {"gain.std": 0.1, "noise.snr_db": 30},
    # Limit local speed changes to 5% to keep the distortion small.
    "E4_time_warp": {"time_warp.max_rate": 0.05},
}


def main() -> None:
    """Run the four augmentation settings in order for each selected model."""
    models = parse_models("Run Phase 1 data augmentation experiments.")
    run_phase("phase1", models, EXPERIMENTS)


if __name__ == "__main__":
    main()

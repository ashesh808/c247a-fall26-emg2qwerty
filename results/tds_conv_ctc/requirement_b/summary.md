# tds_conv_ctc Requirement B results

7 completed runs ranked by validation character error rate (CER). Test scores evaluate the checkpoint selected by validation CER for each run.

**Baseline** had the lowest validation CER at 22.35%. Its test CER was 23.45%.

- **Augmentation.** E1 Channel gain led with 23.19% validation CER and 23.82% test CER.
- **Preprocessing.** E5 Low-pass led with 23.39% validation CER and 26.24% test CER.
- All modifications had higher CER on both validation and test.

## Checkpoint results

| Rank | Experiment | Phase | Settings | Best epoch | Val CER | Test CER | Δ Val (pp) | Δ Test (pp) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Baseline | Baseline | Stock log-spectrogram pipeline | 40 | 22.35% | 23.45% | +0.00 | +0.00 |
| 2 | E1 Channel gain | Augmentation | Gain SD 0.1 | 40 | 23.19% | 23.82% | +0.84 | +0.37 |
| 3 | E5 Low-pass | Preprocessing | Low-pass 450 Hz | 40 | 23.39% | 26.24% | +1.04 | +2.79 |
| 4 | E3 Gain + noise | Augmentation | Gain SD 0.1, SNR 30 dB | 38 | 23.50% | 24.62% | +1.15 | +1.17 |
| 5 | E2 Gaussian noise | Augmentation | SNR 30 dB | 40 | 23.57% | 24.59% | +1.22 | +1.15 |
| 6 | E6 Low-pass + notch | Preprocessing | Low-pass 450 Hz, Notch 60 Hz, Q 30 | 40 | 23.95% | 26.63% | +1.60 | +3.18 |
| 7 | E4 Time warp | Augmentation | Time warp ±5% | 40 | 26.94% | 25.89% | +4.59 | +2.44 |

## Figures

- [Checkpoint CER](figures/01_checkpoint_cer.png)
- [CER change from baseline](figures/02_cer_change_vs_baseline.png)
- [Checkpoint character error breakdown](figures/03_checkpoint_error_breakdown.png)
- [Checkpoint CTC loss](figures/04_checkpoint_ctc_loss.png)
- [Character error rate by epoch](figures/05_cer_learning_curves.png)
- [CTC loss and learning rate](figures/06_ctc_loss_and_learning_rate.png)
- [Character error components by epoch](figures/07_error_component_learning_curves.png)

## Data and interpretation

- CER, insertion, deletion and substitution error rates, CTC loss, and source log paths are in the [checkpoint metrics CSV](checkpoint_metrics.csv).
- Training loss is sampled by global step. Epoch numbers start at 1. See the in-fit scalars in the [training metrics CSV](training_metrics.csv).
- CER is the sum of the insertion, deletion and substitution rates. A positive CER change indicates a higher error rate than the baseline.
- The baseline includes stock band rotation, temporal jitter and SpecAugment. Phase 1 adds training-only augmentations. Phase 2 filters all three splits.
- The comparison covers one participant and one training seed (1501).

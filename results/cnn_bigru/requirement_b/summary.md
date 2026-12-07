# cnn_bigru_ctc Requirement B results

7 completed runs ranked by validation character error rate (CER). Test scores evaluate the checkpoint selected by validation CER for each run.

**E2 Gaussian noise** had the lowest validation CER at 18.52%. Its test CER was 19.84%.

- **Augmentation.** E2 Gaussian noise led with 18.52% validation CER and 19.84% test CER.
- **Preprocessing.** E5 Low-pass led with 20.03% validation CER and 22.04% test CER.

## Checkpoint results

| Rank | Experiment | Phase | Settings | Best epoch | Val CER | Test CER | Δ Val (pp) | Δ Test (pp) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | E2 Gaussian noise | Augmentation | SNR 30 dB | 39 | 18.52% | 19.84% | -2.90 | -2.23 |
| 2 | E1 Channel gain | Augmentation | Gain SD 0.1 | 40 | 19.32% | 18.98% | -2.10 | -3.09 |
| 3 | E3 Gain + noise | Augmentation | Gain SD 0.1, SNR 30 dB | 39 | 19.54% | 18.98% | -1.88 | -3.09 |
| 4 | E5 Low-pass | Preprocessing | Low-pass 450 Hz | 38 | 20.03% | 22.04% | -1.40 | -0.02 |
| 5 | E6 Low-pass + notch | Preprocessing | Low-pass 450 Hz, Notch 60 Hz, Q 30 | 39 | 21.29% | 23.15% | -0.13 | +1.08 |
| 6 | Baseline | Baseline | Stock log-spectrogram pipeline | 35 | 21.42% | 22.07% | +0.00 | +0.00 |
| 7 | E4 Time warp | Augmentation | Time warp ±5% | 40 | 22.06% | 22.04% | +0.64 | -0.02 |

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

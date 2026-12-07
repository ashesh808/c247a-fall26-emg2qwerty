# bilstm_ctc Requirement B results

7 completed runs ranked by validation character error rate (CER). Test scores evaluate the checkpoint selected by validation CER for each run.

**Baseline** had the lowest validation CER at 30.22%. Its test CER was 30.26%.

- **Augmentation.** E2 Gaussian noise led with 30.51% validation CER and 29.48% test CER.
- **Preprocessing.** E5 Low-pass led with 53.32% validation CER and 52.30% test CER.

## Checkpoint results

| Rank | Experiment | Phase | Settings | Best epoch | Val CER | Test CER | Δ Val (pp) | Δ Test (pp) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Baseline | Baseline | Stock log-spectrogram pipeline | 36 | 30.22% | 30.26% | +0.00 | +0.00 |
| 2 | E2 Gaussian noise | Augmentation | SNR 30 dB | 39 | 30.51% | 29.48% | +0.29 | -0.78 |
| 3 | E3 Gain + noise | Augmentation | Gain SD 0.1, SNR 30 dB | 35 | 31.46% | 31.08% | +1.24 | +0.82 |
| 4 | E4 Time warp | Augmentation | Time warp ±5% | 40 | 34.49% | 31.25% | +4.28 | +0.99 |
| 5 | E1 Channel gain | Augmentation | Gain SD 0.1 | 39 | 34.98% | 34.28% | +4.76 | +4.02 |
| 6 | E5 Low-pass | Preprocessing | Low-pass 450 Hz | 40 | 53.32% | 52.30% | +23.11 | +22.04 |
| 7 | E6 Low-pass + notch | Preprocessing | Low-pass 450 Hz, Notch 60 Hz, Q 30 | 39 | 56.54% | 56.49% | +26.32 | +26.24 |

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

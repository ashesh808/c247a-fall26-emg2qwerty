# TDS Conv-CTC training data efficiency

Requirement D varies the number of training sessions for one participant. The saved configurations share their validation and test sessions, model, decoder, epoch budget, batch size, and training seed (1501). The 16-session reference comes from 21-41-35.

| Training sessions | Share | Selected epoch | Fit steps | Val. CER | Test CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12.5% | 2 | 720 | 100.00% | 100.00% |
| 4 | 25.0% | 39 | 1,280 | 91.80% | 90.45% |
| 8 | 50.0% | 36 | 2,480 | 64.95% | 61.75% |
| 16 | 100.0% | 40 | 4,800 | 22.35% | 23.45% |

The standalone validation and test events evaluate the checkpoint that first attained the minimum validation CER. Epochs are numbered from 1. Fit steps are the total optimizer steps at the end of training.

Larger splits have more training examples and more updates per epoch. The comparisons use a fixed epoch budget and one seed.

## Figures and data

- [CER by training sessions](figures/01_cer_vs_training_sessions.png)
- Dots mark selected checkpoints in the [validation learning curves](figures/02_validation_cer_learning_curves.png).
- [Checkpoint metrics](checkpoint_metrics.csv)
- [In-fit TensorBoard scalars](training_metrics.csv)

## Input coverage

- Skipped 18-03-57 (no completed training and standalone evaluation events).
- Skipped 18-04-29 (no completed training and standalone evaluation events).

# CNN–BiGRU-CTC training data efficiency

Requirement D varies the number of training sessions for one participant. The saved configurations share their validation and test sessions, model, decoder, epoch budget, batch size, and training seed (1501). The 16-session reference comes from cnn_bigru/baseline/cnn_bigru_ctc/runs/full_data.

| Training sessions | Share | Selected epoch | Fit steps | Val. CER | Test CER |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12.5% | 34 | 720 | 99.96% | 99.22% |
| 4 | 25.0% | 40 | 1,280 | 72.84% | 66.31% |
| 8 | 50.0% | 40 | 2,480 | 28.42% | 26.63% |
| 16 | 100.0% | 35 | 4,800 | 21.42% | 22.07% |

The standalone validation and test events evaluate the checkpoint that first attained the minimum validation CER. Epochs are numbered from 1. Fit steps are the total optimizer steps at the end of training.

Larger splits have more training examples and more updates per epoch. The comparisons use a fixed epoch budget and one seed.

## Figures and data

- [CER by training sessions](figures/01_cer_vs_training_sessions.png)
- Dots mark selected checkpoints in the [validation learning curves](figures/02_validation_cer_learning_curves.png).
- [Checkpoint metrics](checkpoint_metrics.csv)
- [In-fit TensorBoard scalars](training_metrics.csv)

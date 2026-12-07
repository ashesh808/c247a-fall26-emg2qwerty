# cnn_bigru_ctc baseline results

The stock log-spectrogram pipeline achieved **21.42% validation CER** and **22.07% test CER**.

## Run details

- Source log `baseline/cnn_bigru_ctc/runs/full_data/results.txt`.
- Selected checkpoint at epoch 35 and optimizer step 4200.
- Recording session counts were 16 training, 1 validation, 1 test.
- Training seed was 1501.
- Batch size was 32.
- Configured epochs was 40.

## Data

- Validation and test error rates and CTC loss. [Checkpoint metrics CSV](checkpoint_metrics.csv)
- Scalars from training and validation during fitting. [Training metrics CSV](training_metrics.csv)

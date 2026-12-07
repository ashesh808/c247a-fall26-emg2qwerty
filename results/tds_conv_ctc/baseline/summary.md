# tds_conv_ctc baseline results

The stock log-spectrogram pipeline achieved **22.35% validation CER** and **23.45% test CER**.

## Run details

- Source log `21-41-35/results.txt`.
- Selected checkpoint at epoch 40 and optimizer step 4800.
- Recording session counts were 16 training, 1 validation, 1 test.
- Training seed was 1501.
- Batch size was 32.
- Configured epochs was 40.

## Data

- Validation and test error rates and CTC loss. [Checkpoint metrics CSV](checkpoint_metrics.csv)
- Scalars from training and validation during fitting. [Training metrics CSV](training_metrics.csv)

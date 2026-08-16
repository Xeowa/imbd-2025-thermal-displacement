# Methodology

## Task formulation

For each source CSV, a sample contains `history_length=200` rows of sensor features and predicts `Disp.X` and `Disp.Z` at the next row. Windows advance by `stride=100` during training.

Feature detection follows the competition schema:

- A column containing `time`, or the first column as fallback
- Columns beginning with `PT`
- Columns beginning with `TC`
- Columns containing `Motor`
- The first two columns containing `Disp` as regression targets

The detected schema is stored in the checkpoint and required again during prediction.

## Leakage-aware validation

The original submission constructed overlapping windows first and then randomly split those windows. This can place nearly identical windows from one machine run in both training and validation sets.

The portfolio implementation instead:

1. Sorts source files deterministically.
2. Shuffles them with a fixed seed.
3. Reserves complete files for validation.
4. Fits feature and target scalers only on training files.
5. Builds windows independently for the two groups.

This is a stricter estimate of generalization across operating runs. It will not necessarily reproduce the historical `1.269709 μm` value.

## Model

Each feature row is projected to `d_model=256` and receives a learned positional embedding. Six residual blocks then apply:

1. Layer normalization
2. Input and gate projections
3. Depthwise one-dimensional convolution over time
4. A learned recurrent state update with sigmoid decay
5. SiLU gating and output projection
6. Residual addition

The final time step passes through a two-layer regression head that outputs `Disp.X` and `Disp.Z`.

This is a small custom architecture inspired by Mamba-style state-space sequence modeling. It is not an implementation of selective scan and should not be benchmarked as the official Mamba architecture.

## Optimization

- AdamW with weight decay `0.01`
- OneCycleLR learning-rate schedule
- Huber loss
- Gradient clipping at `1.0`
- Early stopping on validation RMSE
- Fixed seeds for Python, NumPy, and PyTorch

## Prediction contract

Inference retains the original file name, row order, column order, and all known target values. Only missing target cells are filled. Each missing row uses the preceding 200 feature rows; short histories are left-padded with the earliest available row.

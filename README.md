# IMBD 2025 Thermal Displacement Prediction

[![CI](https://github.com/Xeowa/imbd-2025-thermal-displacement/actions/workflows/ci.yml/badge.svg)](https://github.com/Xeowa/imbd-2025-thermal-displacement/actions/workflows/ci.yml)

- **Competition:** IMBD 競賽（2025 全國智慧製造大數據分析競賽；教育部指導）
- **Official website:** <https://imbd2025.thu.edu.tw/>

A reproducibility-focused portfolio release for the preliminary round of the **2025 National Intelligent Manufacturing Big Data Analysis Competition (IMBD)**. The project predicts CNC lathe thermal displacement from multivariate sensor sequences using a compact, Mamba-inspired neural architecture.

## Result at a glance

| Item | Result |
| --- | --- |
| Competition outcome | **Finalist** after the preliminary round |
| Team | Three students and one faculty advisor |
| Portfolio owner role | Team lead |
| Task | Predict `Disp.X` and `Disp.Z` thermal displacement |
| Historical internal validation | Best RMSE `1.269709 μm` |
| Core approach | 200-step windows and a six-layer Mamba-inspired regressor |

The faculty advisor suggested investigating Mamba-style sequence modeling; the student team adapted the idea to the competition's sensor schema, sliding-window formulation, scaling strategy, and two-axis regression objective.

The RMSE above comes from the original window-level validation procedure. Because overlapping windows from the same source file could appear in both splits, it may be optimistic. This portfolio version changes validation to a deterministic **file-level split** and labels the historical value rather than presenting it as an official score.

### Historical training trace

![Historical preliminary-round training loss and validation RMSE](docs/assets/historical-training-curve.png)

*Historical preliminary-round trace reproduced from the submitted team report. Training loss is Huber loss on standardized targets, whereas validation RMSE is reported in μm; the shared axis is useful for viewing trends, not comparing magnitudes. The curve is not an official leaderboard score or a result from the cleaned file-level split.*

See [docs/results.md](docs/results.md) for the result provenance and interpretation boundary.

## Problem

The organizer supplied 43 training CSV files and 13 test CSV files collected under different spindle speeds, feed rates, and temperature conditions. Each row contains time, 21 point sensors, three motor signals, and two target displacements. Test files expose the first 100 targets; the remaining `Disp.X` and `Disp.Z` values must be predicted.

Official sources: [competition site](https://imbd2025.thu.edu.tw/) and [finalist announcement](https://imbd2025.thu.edu.tw/news/%E6%B1%BA%E8%B3%BD%E5%90%8D%E5%96%AE%E5%85%AC%E5%91%8A-4/).

## Method

```mermaid
flowchart LR
    A[Official sensor CSV files] --> B[Schema detection]
    B --> C[File-level train/validation split]
    C --> D[Training-only standardization]
    D --> E[200-step sliding windows]
    E --> F[Mamba-inspired residual blocks]
    F --> G[Disp.X and Disp.Z regression]
    G --> H[Fill missing test targets only]
```

The neural block is inspired by gated state-space sequence models, but it is **not** the official Mamba implementation and does not claim architectural equivalence to `mamba_ssm`. The name is retained as project provenance; the code uses the more precise `MambaInspiredBlock` class name.

## Improvements over the competition submission

- Replaced machine-specific `/Users/...` paths with command-line arguments.
- Split validation by source file to reduce temporal and overlap leakage.
- Added deterministic seeds and a saved experiment configuration.
- Consolidated duplicated training and inference implementations into one package.
- Added schema, windowing, split, model-training, checkpoint, and prediction tests that use synthetic data only.
- Separated CPU-compatible dependencies from optional CUDA installation guidance.
- Documented data ownership, result provenance, limitations, and team roles.

## Repository layout

```text
.
├── configs/default.json
├── docs/assets/historical-training-curve.png
├── docs/methodology.md
├── docs/results.md
├── src/thermal_mamba/
│   ├── data.py
│   ├── model.py
│   ├── engine.py
│   └── cli.py
├── tests/
├── DATA_USAGE.md
├── requirements.txt
└── requirements-ci.txt
```

## Set up

Requirements: Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The default PyPI installation is hardware-neutral. Install a CUDA-specific PyTorch build separately only when it matches the local driver and the official PyTorch compatibility matrix.

## Train

Place organizer-authorized CSV files outside the repository, then run:

```bash
thermal-mamba train \
  --train-dir /path/to/train \
  --output-dir outputs/experiment-01 \
  --epochs 200 \
  --seed 42
```

## Predict

```bash
thermal-mamba predict \
  --test-dir /path/to/test \
  --checkpoint outputs/experiment-01/best_model.pth \
  --output-dir outputs/predictions
```

Prediction preserves every existing target and fills only missing `Disp.X` or `Disp.Z` values. Output filenames and column order match the input files.

## Test without competition data

```bash
pip install -r requirements-ci.txt
python -m unittest discover -s tests -v
python -m compileall -q src
```

The CI suite also performs a one-epoch, small-model smoke test covering checkpoint creation and missing-target prediction. It uses generated numeric rows only.

## Data and final-round boundary

The organizer's industrial datasets, submission CSVs, spreadsheets, templates, and final-round materials are not included. The official rules prohibit public reproduction or disclosure of final-round data. See [DATA_USAGE.md](DATA_USAGE.md).

## Authorship and attribution

This was a four-person competition team consisting of three students and one faculty advisor. The portfolio owner served as team lead. Individual names and contact information are intentionally omitted until every contributor agrees to public attribution.

See [NOTICE.md](NOTICE.md) for the Mamba paper citation and the distinction between inspiration and implementation. No open-source license is attached yet; public licensing of student-authored code requires agreement from all student contributors.

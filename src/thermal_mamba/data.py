"""Data schema, splitting, scaling, and sequence construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ColumnSpec:
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, str]


def detect_columns(frame: pd.DataFrame) -> ColumnSpec:
    columns = [str(column) for column in frame.columns]
    if not columns:
        raise ValueError("Input CSV has no columns.")

    time_columns = [column for column in columns if "time" in column.lower()]
    if not time_columns:
        time_columns = [columns[0]]
    point_columns = [column for column in columns if column.startswith(("PT", "TC"))]
    motor_columns = [column for column in columns if "motor" in column.lower()]
    target_columns = [column for column in columns if "disp" in column.lower()]

    features = tuple(dict.fromkeys(time_columns + point_columns + motor_columns))
    if len(target_columns) < 2:
        raise ValueError("Expected at least two displacement columns containing 'Disp'.")
    if not features:
        raise ValueError("No usable feature columns were detected.")
    return ColumnSpec(features, (target_columns[0], target_columns[1]))


def load_csv(path: Path, spec: ColumnSpec | None = None) -> tuple[pd.DataFrame, ColumnSpec]:
    frame = pd.read_csv(path)
    detected = spec or detect_columns(frame)
    missing = [
        column
        for column in detected.feature_columns + detected.target_columns
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    return frame, detected


def split_files(
    files: Sequence[Path], validation_ratio: float = 0.2, seed: int = 42
) -> tuple[list[Path], list[Path]]:
    if len(files) < 2:
        raise ValueError("At least two source files are required for a file-level split.")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be between 0 and 1.")

    ordered = sorted(Path(path) for path in files)
    random.Random(seed).shuffle(ordered)
    validation_count = max(1, round(len(ordered) * validation_ratio))
    validation_count = min(validation_count, len(ordered) - 1)
    return ordered[validation_count:], ordered[:validation_count]


def fit_scalers(
    frames: Iterable[pd.DataFrame], spec: ColumnSpec
) -> tuple[object, object]:
    from sklearn.preprocessing import StandardScaler

    feature_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    for frame in frames:
        feature_rows.append(frame.loc[:, spec.feature_columns].to_numpy(dtype=np.float32))
        targets = frame.loc[:, spec.target_columns].to_numpy(dtype=np.float32)
        target_rows.append(targets[np.isfinite(targets).all(axis=1)])
    if not feature_rows or not target_rows:
        raise ValueError("No data was supplied for scaler fitting.")
    targets = np.vstack(target_rows)
    if not len(targets):
        raise ValueError("Training files contain no complete target rows.")
    return StandardScaler().fit(np.vstack(feature_rows)), StandardScaler().fit(targets)


def make_windows(
    frame: pd.DataFrame,
    spec: ColumnSpec,
    history_length: int = 200,
    stride: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    if history_length < 1 or stride < 1:
        raise ValueError("history_length and stride must be positive.")
    features = frame.loc[:, spec.feature_columns].to_numpy(dtype=np.float32)
    targets = frame.loc[:, spec.target_columns].to_numpy(dtype=np.float32)
    windows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for target_index in range(history_length, len(frame), stride):
        target = targets[target_index]
        if not np.isfinite(target).all():
            continue
        windows.append(features[target_index - history_length : target_index])
        labels.append(target)
    if not windows:
        return (
            np.empty((0, history_length, len(spec.feature_columns)), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
        )
    return np.stack(windows), np.stack(labels)


class WindowDataset:
    """A lazy-PyTorch dataset assembled from complete source files."""

    def __init__(
        self,
        files: Sequence[Path],
        spec: ColumnSpec,
        feature_scaler: object,
        target_scaler: object,
        history_length: int = 200,
        stride: int = 100,
    ) -> None:
        window_batches: list[np.ndarray] = []
        target_batches: list[np.ndarray] = []
        for path in files:
            frame, _ = load_csv(path, spec)
            windows, targets = make_windows(frame, spec, history_length, stride)
            if len(windows):
                window_batches.append(windows)
                target_batches.append(targets)
        if not window_batches:
            raise ValueError("No complete training windows were generated.")

        self.windows = np.concatenate(window_batches)
        self.targets = np.concatenate(target_batches)
        shape = self.windows.shape
        self.windows = feature_scaler.transform(
            self.windows.reshape(-1, shape[-1])
        ).reshape(shape).astype(np.float32)
        self.targets = target_scaler.transform(self.targets).astype(np.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        import torch

        return torch.from_numpy(self.windows[index]), torch.from_numpy(self.targets[index])

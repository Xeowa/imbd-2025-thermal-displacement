"""Training, evaluation, checkpointing, and prediction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import ColumnSpec, WindowDataset, fit_scalers, load_csv, split_files
from .model import ThermalDisplacementRegressor


@dataclass(frozen=True)
class TrainingConfig:
    history_length: int = 200
    stride: int = 100
    d_model: int = 256
    d_state: int = 32
    layers: int = 6
    expand: int = 2
    dropout: float = 0.2
    epochs: int = 200
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    patience: int = 30
    validation_ratio: float = 0.2
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    target_scaler,
    device: torch.device,
) -> float:
    model.eval()
    squared_error = 0.0
    value_count = 0
    with torch.no_grad():
        for features, targets in loader:
            predictions = model(features.to(device)).cpu().numpy()
            predicted_original = target_scaler.inverse_transform(predictions)
            target_original = target_scaler.inverse_transform(targets.numpy())
            squared_error += float(np.square(predicted_original - target_original).sum())
            value_count += int(np.prod(target_original.shape))
    return float(np.sqrt(squared_error / value_count))


def train(
    files: Sequence[Path], output_directory: Path, config: TrainingConfig
) -> dict[str, object]:
    set_seed(config.seed)
    output_directory.mkdir(parents=True, exist_ok=True)
    train_files, validation_files = split_files(
        files, config.validation_ratio, config.seed
    )

    training_frames: list[pd.DataFrame] = []
    spec: ColumnSpec | None = None
    for path in train_files:
        frame, spec = load_csv(path, spec)
        training_frames.append(frame)
    assert spec is not None
    feature_scaler, target_scaler = fit_scalers(training_frames, spec)

    train_dataset = WindowDataset(
        train_files,
        spec,
        feature_scaler,
        target_scaler,
        config.history_length,
        config.stride,
    )
    validation_dataset = WindowDataset(
        validation_files,
        spec,
        feature_scaler,
        target_scaler,
        config.history_length,
        config.stride,
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, generator=generator
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=config.batch_size, shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ThermalDisplacementRegressor(
        input_dim=len(spec.feature_columns),
        d_model=config.d_model,
        d_state=config.d_state,
        layers=config.layers,
        expand=config.expand,
        dropout=config.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.epochs,
    )
    criterion = nn.HuberLoss(delta=1.0)

    history: list[dict[str, float | int]] = []
    best_rmse = float("inf")
    epochs_without_improvement = 0
    checkpoint_path = output_directory / "best_model.pth"

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            predictions = model(features.to(device))
            loss = criterion(predictions, targets.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        validation_rmse = _evaluate(model, validation_loader, target_scaler, device)
        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader),
            "validation_rmse": validation_rmse,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(record)
        print(json.dumps(record))

        if validation_rmse < best_rmse - 1e-4:
            best_rmse = validation_rmse
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "column_spec": asdict(spec),
                    "feature_scaler": feature_scaler,
                    "target_scaler": target_scaler,
                    "best_validation_rmse": best_rmse,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    summary = {
        "best_validation_rmse": best_rmse,
        "epochs_completed": len(history),
        "train_files": [path.name for path in train_files],
        "validation_files": [path.name for path in validation_files],
        "config": asdict(config),
    }
    (output_directory / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (output_directory / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, object]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def predict(files: Sequence[Path], checkpoint_path: Path, output_directory: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _load_checkpoint(checkpoint_path, device)
    config = TrainingConfig(**checkpoint["config"])
    raw_spec = checkpoint["column_spec"]
    spec = ColumnSpec(
        tuple(raw_spec["feature_columns"]), tuple(raw_spec["target_columns"])
    )
    feature_scaler = checkpoint["feature_scaler"]
    target_scaler = checkpoint["target_scaler"]
    model = ThermalDisplacementRegressor(
        input_dim=len(spec.feature_columns),
        d_model=config.d_model,
        d_state=config.d_state,
        layers=config.layers,
        expand=config.expand,
        dropout=config.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    output_directory.mkdir(parents=True, exist_ok=True)

    for path in sorted(files):
        frame, _ = load_csv(path, spec)
        features = frame.loc[:, spec.feature_columns].to_numpy(dtype=np.float32)
        scaled_features = feature_scaler.transform(features).astype(np.float32)
        targets = frame.loc[:, spec.target_columns]
        missing_rows = np.flatnonzero(targets.isna().any(axis=1).to_numpy())
        windows: list[np.ndarray] = []
        for row in missing_rows:
            left = max(0, row - config.history_length)
            window = scaled_features[left:row]
            if len(window) == 0:
                window = scaled_features[0:1]
            if len(window) < config.history_length:
                padding = np.repeat(window[0:1], config.history_length - len(window), axis=0)
                window = np.concatenate((padding, window), axis=0)
            windows.append(window)

        if windows:
            batch = torch.from_numpy(np.stack(windows)).to(device)
            with torch.no_grad():
                predicted_scaled = model(batch).cpu().numpy()
            predictions = target_scaler.inverse_transform(predicted_scaled)
            for index, row in enumerate(missing_rows):
                for target_offset, column in enumerate(spec.target_columns):
                    if pd.isna(frame.at[row, column]):
                        frame.at[row, column] = float(predictions[index, target_offset])

        frame.to_csv(output_directory / path.name, index=False)

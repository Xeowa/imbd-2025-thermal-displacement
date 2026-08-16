"""Command-line interface for training and prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

from .engine import TrainingConfig, predict, train


def csv_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError(f"No CSV files found in {directory}")
    return files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thermal-mamba")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train with a file-level split.")
    train_parser.add_argument("--train-dir", required=True, type=Path)
    train_parser.add_argument("--output-dir", required=True, type=Path)
    train_parser.add_argument("--epochs", type=int, default=200)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--validation-ratio", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)

    predict_parser = subparsers.add_parser("predict", help="Fill missing targets.")
    predict_parser.add_argument("--test-dir", required=True, type=Path)
    predict_parser.add_argument("--checkpoint", required=True, type=Path)
    predict_parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "train":
        config = TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            validation_ratio=args.validation_ratio,
            seed=args.seed,
        )
        summary = train(csv_files(args.train_dir), args.output_dir, config)
        print(f"Best validation RMSE: {summary['best_validation_rmse']:.6f}")
    else:
        predict(csv_files(args.test_dir), args.checkpoint, args.output_dir)
        print(f"Predictions written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

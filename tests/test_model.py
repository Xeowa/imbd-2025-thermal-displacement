from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import torch
except ImportError:  # The GitHub Actions environment installs PyTorch.
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this local environment.")
class ModelSmokeTests(unittest.TestCase):
    @staticmethod
    def _write_run(path: Path, offset: float, missing_targets: bool = False) -> None:
        rows = 24
        values = np.arange(rows, dtype=np.float32) + offset
        frame = pd.DataFrame(
            {
                "Time": values,
                "PT01": 20.0 + values,
                "TC01": 21.0 + values,
                "Spindle Motor": 22.0 + values,
                "Disp.X": values * 0.5,
                "Disp.Z": values * -0.25,
            }
        )
        if missing_targets:
            frame.loc[12:, ["Disp.X", "Disp.Z"]] = np.nan
        frame.to_csv(path, index=False)

    def test_training_checkpoint_and_missing_target_prediction(self) -> None:
        from thermal_mamba.engine import TrainingConfig, predict, train

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_directory = root / "train"
            output_directory = root / "output"
            prediction_directory = root / "predictions"
            train_directory.mkdir()
            self._write_run(train_directory / "run-a.csv", 0.0)
            self._write_run(train_directory / "run-b.csv", 1.0)

            config = TrainingConfig(
                history_length=4,
                stride=4,
                d_model=8,
                d_state=4,
                layers=1,
                expand=1,
                dropout=0.0,
                epochs=1,
                batch_size=2,
                patience=1,
                validation_ratio=0.5,
                seed=7,
            )
            summary = train(sorted(train_directory.glob("*.csv")), output_directory, config)
            checkpoint = output_directory / "best_model.pth"
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(np.isfinite(summary["best_validation_rmse"]))

            test_file = root / "test.csv"
            self._write_run(test_file, 2.0, missing_targets=True)
            predict([test_file], checkpoint, prediction_directory)

            predicted = pd.read_csv(prediction_directory / test_file.name)
            self.assertFalse(predicted.loc[12:, ["Disp.X", "Disp.Z"]].isna().any().any())
            np.testing.assert_allclose(
                predicted.loc[:11, ["Disp.X", "Disp.Z"]],
                pd.read_csv(test_file).loc[:11, ["Disp.X", "Disp.Z"]],
            )


if __name__ == "__main__":
    unittest.main()

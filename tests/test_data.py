from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thermal_mamba.data import detect_columns, make_windows, split_files  # noqa: E402


def synthetic_frame(rows: int = 8) -> pd.DataFrame:
    values = np.arange(rows, dtype=np.float32)
    return pd.DataFrame(
        {
            "Time": values,
            "PT01": 20.0 + values,
            "TC01": 21.0 + values,
            "Spindle Motor": 22.0 + values,
            "Disp.X": values * 2,
            "Disp.Z": values * -1,
        }
    )


class DataTests(unittest.TestCase):
    def test_detect_columns_matches_competition_schema(self) -> None:
        spec = detect_columns(synthetic_frame())
        self.assertEqual(
            spec.feature_columns, ("Time", "PT01", "TC01", "Spindle Motor")
        )
        self.assertEqual(spec.target_columns, ("Disp.X", "Disp.Z"))

    def test_windows_use_history_to_predict_next_row(self) -> None:
        frame = synthetic_frame()
        spec = detect_columns(frame)
        windows, targets = make_windows(frame, spec, history_length=3, stride=2)
        self.assertEqual(windows.shape, (3, 3, 4))
        self.assertEqual(targets.shape, (3, 2))
        np.testing.assert_array_equal(windows[0, :, 0], [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(targets[0], [6.0, -3.0])

    def test_file_split_is_deterministic_and_disjoint(self) -> None:
        files = [Path(f"run-{index}.csv") for index in range(10)]
        train_a, validation_a = split_files(files, validation_ratio=0.2, seed=7)
        train_b, validation_b = split_files(files, validation_ratio=0.2, seed=7)
        self.assertEqual((train_a, validation_a), (train_b, validation_b))
        self.assertFalse(set(train_a) & set(validation_a))
        self.assertEqual(len(validation_a), 2)


if __name__ == "__main__":
    unittest.main()

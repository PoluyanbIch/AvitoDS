from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from recsys.up_prepare import EXTRA_FOLDS, MIN_FREE_BYTES, peak_memory_bytes, workspace_size


class PreparationTest(unittest.TestCase):
    def test_additional_folds_are_asof_training_windows(self):
        self.assertEqual([(fold.name, fold.cutoff_us, fold.role) for fold in EXTRA_FOLDS], [
            ("m144h", -144 * 3_600_000_000, "additional_train"),
            ("m120h", -120 * 3_600_000_000, "additional_train"),
            ("m96h", -96 * 3_600_000_000, "additional_train"),
        ])
        self.assertTrue(all(fold.horizon_us == 24 * 3_600_000_000 for fold in EXTRA_FOLDS))


    def test_resource_helpers_are_nonnegative(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "x").write_bytes(b"abc")
            self.assertEqual(workspace_size(path), 3)
        self.assertEqual(MIN_FREE_BYTES, 15 * 1024**3)
        self.assertTrue(peak_memory_bytes() is None or peak_memory_bytes() > 0)

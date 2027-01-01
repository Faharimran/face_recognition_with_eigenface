"""Optional checks on synthetic labels. Run with python -m unittest -v test_sklearn."""

from importlib.util import find_spec
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from evaluation import accuracy, confusion_matrix


# The experiment itself never imports scikit-learn.
HAS_SKLEARN = find_spec("sklearn") is not None
if HAS_SKLEARN:
    from sklearn import metrics


@unittest.skipUnless(HAS_SKLEARN, "Optional scikit-learn package is absent.")
class TestSklearnAgreement(unittest.TestCase):
    def test_known_labels(self):
        # ID 30 only appears as a guess. The matrix still needs its row.
        truth = [20, 10, 20, 10]
        guesses = [20, 10, 30, 10]
        ids, counts = confusion_matrix(truth, guesses)
        np.testing.assert_array_equal(ids, [10, 20, 30])
        np.testing.assert_array_equal(counts, [[2, 0, 0], [0, 1, 1], [0, 0, 0]])
        self.assertEqual(accuracy(truth, guesses), 0.75)
        self.assertAlmostEqual(accuracy(truth, guesses), metrics.accuracy_score(truth, guesses))
        np.testing.assert_array_equal(counts, metrics.confusion_matrix(truth, guesses))

    def test_saved_synthetic_predictions(self):
        path = Path(__file__).resolve().parent / "synthetic_results" / "test_predictions.csv"
        predictions = pd.read_csv(path)
        groups = predictions.groupby(["condition", "method"])
        self.assertEqual(groups.ngroups, 22)  # 11 conditions and two methods
        for (condition, method), group in groups:
            with self.subTest(condition=condition, method=method):
                self.assertEqual(len(group), 64)
                truth = group["actual_id"].to_numpy()
                guesses = group["predicted_id"].to_numpy()
                reference = metrics.accuracy_score(truth, guesses)
                self.assertAlmostEqual(accuracy(truth, guesses), reference)

                # Use matching ID order for the actual rows and predicted columns.
                ids, counts = confusion_matrix(truth, guesses)
                expected = metrics.confusion_matrix(truth, guesses, labels=ids)
                np.testing.assert_array_equal(counts, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)

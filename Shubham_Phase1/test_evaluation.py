"""Run with python3 test_evaluation.py. All IDs are synthetic."""

import unittest

import numpy as np

from evaluation import accuracy, error_rate, misclassified_indices


class TestAccuracy(unittest.TestCase):
    def test_three_out_of_four(self):
        y_true = [1, 2, 3, 4]
        y_pred = [1, 2, 2, 4]  # Only the third prediction is wrong.
        self.assertEqual(accuracy(y_true, y_pred), 0.75)

    def test_all_correct(self):
        labels = np.array(["A", "B", "A"])
        self.assertEqual(accuracy(labels, labels), 1.0)

    def test_all_wrong(self):
        self.assertEqual(accuracy([1, 2], [2, 1]), 0.0)

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            accuracy([], [])

    def test_missing_prediction(self):
        with self.assertRaises(ValueError):
            accuracy([1, 2], [1])

    def test_column_instead_of_vector(self):
        with self.assertRaises(ValueError):
            accuracy([1, 2], np.array([[1], [2]]))


class TestErrors(unittest.TestCase):
    def test_one_error_in_four(self):
        truth = [1, 2, 3, 4]
        guesses = [1, 2, 2, 4]
        self.assertEqual(error_rate(truth, guesses), 0.25)
        np.testing.assert_array_equal(misclassified_indices(truth, guesses), [2])

    def test_positions_with_repeated_string_ids(self):
        truth = np.array(["A", "B", "A", "B", "A"])
        guesses = np.array(["B", "B", "A", "A", "B"])
        positions = misclassified_indices(truth, guesses)
        np.testing.assert_array_equal(positions, [0, 3, 4])
        np.testing.assert_array_equal(truth[positions], ["A", "B", "A"])
        self.assertAlmostEqual(error_rate(truth, guesses), 3 / 5)

    def test_all_correct_returns_empty_integer_vector(self):
        self.assertEqual(error_rate([5], [5]), 0.0)
        positions = misclassified_indices([5], [5])
        self.assertEqual(positions.shape, (0,))
        self.assertTrue(np.issubdtype(positions.dtype, np.integer))

    def test_all_wrong(self):
        self.assertEqual(error_rate([10, 20], [20, 10]), 1.0)
        np.testing.assert_array_equal(misclassified_indices([10, 20], [20, 10]), [0, 1])

    def test_error_rate_complements_accuracy(self):
        truth, guesses = [1, 2, 3], [1, 2, 1]
        self.assertAlmostEqual(error_rate(truth, guesses), 1 / 3)
        self.assertAlmostEqual(error_rate(truth, guesses) + accuracy(truth, guesses), 1.0)

    def test_invalid_inputs(self):
        # Refuse empty vectors, missing guesses and shapes that could broadcast.
        bad_pairs = [([], []), ([1, 2], [1]), (1, 1),
                     ([[1], [2]], [1, 2]), ([1, 2], [[1, 2]])]
        for metric in (error_rate, misclassified_indices):
            for truth, guesses in bad_pairs:
                with self.subTest(metric=metric.__name__, truth=truth, guesses=guesses):
                    with self.assertRaises(ValueError):
                        metric(truth, guesses)


if __name__ == "__main__":
    unittest.main(verbosity=2)

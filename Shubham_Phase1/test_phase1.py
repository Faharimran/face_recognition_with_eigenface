"""Small known answers for each part of the synthetic evaluation pipeline."""

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from functools import partial
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import demo_models
from evaluation import select_k, confusion_matrix
from experiments import validation_runs, summarize, predict_conditions, score_predictions
from figures import validation_chart, plt
from robustness import brightness, occlude, query_variants
from run_phase1 import run
from synthetic import make_faces, split_indices


class TestLabelsAndSplits(unittest.TestCase):
    def test_select_known_best(self):
        self.assertEqual(select_k([1, 2, 3], [0.50, 0.75, 0.25]), 2)

    def test_tie_chooses_smaller_k_even_if_unsorted(self):
        self.assertEqual(select_k([5, 1, 3], [0.75, 0.5, 0.75]), 3)

    def test_bad_candidates_or_scores(self):
        for ks, scores in [([], []), ([1], [1, 0]), ([0], [1]), ([1], [75]),
                           ([1], [np.nan]), ([1.2], [0.4])]:
            with self.assertRaises(ValueError):
                select_k(ks, scores)

    def test_confusion_rows_are_actual_ids(self):
        ids, counts = confusion_matrix([1, 1, 2], [1, 2, 2])
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_array_equal(counts, [[1, 1], [0, 1]])

    def test_synthetic_counts_and_repeatability(self):
        X, y, Q, labels = make_faces(people=2, development=2, held_out=1)
        self.assertEqual(X.shape, (4, 480))
        self.assertEqual(Q.shape, (2, 480))
        np.testing.assert_array_equal(y, [1, 1, 2, 2])
        np.testing.assert_array_equal(labels, [1, 2])
        self.assertTrue(np.all((X >= 0) & (X <= 1)))
        np.testing.assert_array_equal(X, make_faces(2, 2, 1)[0])
        self.assertEqual(len(np.unique(np.vstack([X, Q]), axis=0)), 6)

    def test_balanced_disjoint_split(self):
        y = np.array([3, 5, 3, 5, 3, 5])
        train, val = split_indices(y, 1, 11)
        np.testing.assert_array_equal(y[train], [[3, 3], [5, 5]])
        np.testing.assert_array_equal(y[val], [3, 5])
        np.testing.assert_array_equal(np.sort(np.r_[train.ravel(), val]), np.arange(6))
        np.testing.assert_array_equal(train, split_indices(y, 1, 11)[0])

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            split_indices([1, 1, 2], 1, 11)
        with self.assertRaises(ValueError):
            split_indices([1, 1, 2, 2], 2, 11)


class TestDemoModels(unittest.TestCase):
    def test_one_varying_pixel(self):
        X = np.array([[0, 4], [1, 4], [2, 4]])
        mean, V = demo_models.fit_pca(X, 1)
        np.testing.assert_allclose(mean, [1, 4])
        # Each SVD vector can have either sign.
        np.testing.assert_allclose(abs(V), [[1], [0]])
        Z = demo_models.project(X, (mean, V), 1)
        np.testing.assert_allclose(Z @ V.T + mean, X, atol=1e-12)

    def test_projection_uses_training_mean(self):
        model = (np.array([2, 5]), np.eye(2))
        np.testing.assert_allclose(demo_models.project([[5, 8]], model, 1), [[3]])

    def test_reject_excess_rank(self):
        with self.assertRaises(ValueError):
            demo_models.fit_pca([[0, 0], [1, 0], [2, 0]], 2)

    def test_nearest_coordinates_and_tie(self):
        pred = demo_models.predict([[0, 0], [4, 0]], ["A", "B"], [[1, 0], [3, 1], [2, 0]])
        np.testing.assert_array_equal(pred, ["A", "B", "A"])


class TestChanges(unittest.TestCase):
    def test_brightness_clipping(self):
        X = np.array([[0.2, 0.8]])
        np.testing.assert_allclose(brightness(X, 2), [[0.4, 1.0]])
        np.testing.assert_allclose(brightness(X, 0.5), [[0.1, 0.4]])
        np.testing.assert_allclose(X, [[0.2, 0.8]])

    def test_mask_positions(self):
        X = np.ones((4, 2))
        for position, expected in [("top", [0, 0, 1, 1]), ("middle", [1, 0, 0, 1]),
                                   ("bottom", [1, 1, 0, 0])]:
            np.testing.assert_array_equal(occlude(X, 0.5, position)[:, 0], expected)
        np.testing.assert_array_equal(X, np.ones((4, 2)))

    def test_extreme_masks_and_invalid_inputs(self):
        X = np.ones((2, 4, 2))
        np.testing.assert_array_equal(occlude(X, 0), X)
        np.testing.assert_array_equal(occlude(X, 1), np.zeros_like(X))
        with self.assertRaises(ValueError):
            occlude(X, 1.5)
        with self.assertRaises(ValueError):
            brightness(X, -1)
        with self.assertRaises(ValueError):
            query_variants([[255, 0]], (2, 1))

    def test_variants_keep_rows_in_order(self):
        X = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
        variants = query_variants(X, (4, 1))
        self.assertEqual(len(variants), 11)
        np.testing.assert_array_equal(variants["Clean"], X)
        np.testing.assert_array_equal(variants["Bottom 25%"], [[1, 1, 1, 0], [0, 0, 0, 0]])
        self.assertTrue(all(v.shape == X.shape for v in variants.values()))


class TestExperimentLogic(unittest.TestCase):
    def test_validation_on_two_separated_groups(self):
        X = np.array([[0], [1], [2], [8], [9], [10]])
        y = np.array([1, 1, 1, 2, 2, 2])
        # All nearest neighbours are from the same ID. One component is enough.
        with patch.object(demo_models, "fit_pca", wraps=demo_models.fit_pca) as fit:
            k, size, membership = validation_runs(
                X, y, candidates=[1], seeds=[11], n_val=1, train_counts=[1, 2], size_k=1)
        self.assertEqual(k.accuracy.tolist(), [1.0])
        self.assertEqual(size.accuracy.tolist(), [1.0, 1.0])
        self.assertEqual(len(membership), 6)
        # Verify the exact rows seen by each fit, including the reduced gallery.
        for call, count in zip(fit.call_args_list, [2, 1, 2], strict=True):
            used = membership[membership.train_rank.between(1, count)]
            np.testing.assert_array_equal(call.args[0], X[used.dev_row])

    def test_summary_sample_sd(self):
        summary = summarize(pd.DataFrame({"k": [1, 1], "accuracy": [0.0, 1.0]}), "k")
        self.assertEqual(summary["mean"].iloc[0], 0.5)
        self.assertAlmostEqual(summary["std"].iloc[0], np.sqrt(0.5))

    def test_clean_predictions_without_labels(self):
        X = np.array([[0.0] * 4, [1.0] * 4])
        table = predict_conditions(X, [1, 2], X[::-1], (4, 1), 1)
        self.assertEqual(len(table), 44)  # 2 images x 2 methods x 11 conditions
        self.assertEqual(table.query("condition == 'Clean'").predicted_id.tolist(), [2, 1, 2, 1])

    def test_percentage_point_drop(self):
        table = pd.DataFrame({"condition": ["Clean", "Clean", "Dark", "Dark"],
                              "method": ["PCA"] * 4, "test_row": [0, 1, 0, 1],
                              "predicted_id": [1, 2, 1, 1]})
        details, summary = score_predictions(table, [1, 2])
        self.assertEqual(details.correct.tolist(), [True, True, True, False])
        self.assertEqual(summary.accuracy.tolist(), [1.0, 0.5])
        self.assertEqual(summary.drop_pp.tolist(), [0.0, 50.0])
        with self.assertRaises(ValueError):
            score_predictions(table.iloc[:-1], [1, 2])

    def test_chart_plots_measured_means(self):
        data = pd.DataFrame({"k": [1, 2], "mean": [0.25, 0.75], "std": [0.1, 0.1],
                             "selected": [False, True]})
        fig = validation_chart(data, "k", "Components", "Example")
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [0.25, 0.75])
        plt.close(fig)

    def test_full_run_is_independent_of_test_labels(self):
        # A tiny dataset with two groups. The groups differ mainly in pixel 1.
        # A curved second feature guarantees rank two in either split.
        X = np.array([[v, 0.05 * v**2, 0, 0] for v in (0, 0.1, 0.2, 0.8, 0.9, 1)])
        y = np.array([1, 1, 1, 2, 2, 2])
        Q = X[[0, -1]]
        options = dict(candidates=[1, 2], seeds=[11, 22], n_val=1, train_counts=[1, 2], size_k=1)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            saved = []
            for labels in ([1, 2], [2, 1]):
                with (patch("run_phase1.make_faces", return_value=(X, y, Q, np.array(labels))),
                      patch("run_phase1.IMAGE_SHAPE", (4, 1)),
                      patch("run_phase1.validation_runs", wraps=partial(validation_runs, **options)) as check,
                      contextlib.redirect_stdout(io.StringIO())):
                    k = run(folder)
                    check.assert_called_once_with(X, y)
                self.assertEqual(k, 1)
                scores = pd.read_csv(folder / "test_conditions.csv")
                saved.append(scores.iloc[0].accuracy)
                self.assertEqual(len(list(folder.glob("*.png"))), 5)
                for png in folder.glob("*.png"):
                    self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(saved, [1.0, 0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)

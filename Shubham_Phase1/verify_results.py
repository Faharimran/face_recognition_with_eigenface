"""Audit the saved synthetic run. Execute with python verify_results.py."""

from pathlib import Path
import numpy as np
import pandas as pd

from evaluation import error_rate, misclassified_indices

folder = Path(__file__).resolve().parent / "synthetic_results"
with np.load(folder / "synthetic_images.npz", allow_pickle=False) as data:
    dev, dev_ids = data["X_dev"], data["y_dev"]
    test, test_ids = data["X_test"], data["y_test"]
assert dev.shape == (192, 480) and test.shape == (64, 480)
assert len(np.unique(np.vstack([dev, test]), axis=0)) == 256

# Each development row must appear exactly once per split.
membership = pd.read_csv(folder / "split_membership.csv")
assert len(membership) == 5 * 192
for seed, rows in membership.groupby("seed"):
    assert sorted(rows.dev_row) == list(range(192))
    np.testing.assert_array_equal(rows.id, dev_ids[rows.dev_row])
    assert (rows.query("role == 'train'").groupby("id").size() == 10).all()
    assert (rows.query("role == 'validation'").groupby("id").size() == 2).all()
    assert rows.query("role == 'validation'").train_rank.eq(0).all()
    for person, group in rows.groupby("id"):
        assert sorted(group.train_rank) == [0, 0] + list(range(1, 11))
print("Passed | 256 unique images and five balanced, disjoint train/validation splits")

# Recompute the means and sample deviations without the experiment functions.
for stem, key, settings in [("validation_k", "k", 13), ("training_size", "images_per_id", 6)]:
    runs = pd.read_csv(folder / f"{stem}_runs.csv")
    summary = pd.read_csv(folder / f"{stem}.csv")
    assert len(summary) == settings and len(runs) == settings * 5
    for _, row in summary.iterrows():
        sample = runs[runs[key] == row[key]]
        assert sorted(sample.seed) == [11, 22, 33, 44, 55]
        values = sample.accuracy.to_numpy()
        np.testing.assert_allclose(row["mean"], np.mean(values))
        np.testing.assert_allclose(row["std"], np.std(values, ddof=1))
chosen = pd.read_csv(folder / "validation_k.csv")
winner = chosen[chosen.selected].k.item()
assert winner == chosen.loc[chosen["mean"] == chosen["mean"].max(), "k"].min()
print("Passed | All 95 validation settings across splits and the validation-only choice")

scores = pd.read_csv(folder / "test_conditions.csv")
predictions = pd.read_csv(folder / "test_predictions.csv")
assert len(scores) == 22 and len(predictions) == 1408
assert not scores.duplicated(["condition", "method"]).any()
assert set(scores.method) == {"PCA", "Pixels"}
assert scores.condition.nunique() == 11
for row in scores.itertuples():
    part = predictions[(predictions.method == row.method) &
                       (predictions.condition == row.condition)]
    assert sorted(part.test_row) == list(range(64))
    np.testing.assert_array_equal(part.actual_id, test_ids[part.test_row])
    matches = part.actual_id == part.predicted_id
    np.testing.assert_array_equal(part.correct, matches)
    assert row.correct == matches.sum() and row.total == 64
    np.testing.assert_allclose(row.accuracy, matches.mean())
    # Compare positions in this group with the saved per-image correctness flags.
    wrong = misclassified_indices(part.actual_id, part.predicted_id)
    np.testing.assert_array_equal(part.test_row.to_numpy()[wrong], part.loc[~part.correct, "test_row"])
    np.testing.assert_allclose(error_rate(part.actual_id, part.predicted_id),
                               (row.total - row.correct) / row.total)
    baseline = scores.loc[(scores.method == row.method) & (scores.condition == "Clean"),
                          "accuracy"].item()
    np.testing.assert_allclose(row.drop_pp, (baseline - matches.mean()) * 100)
print("Passed | 1,408 predictions, accuracy, error rates, mistake positions and drops")

clean = predictions.query("method == 'PCA' and condition == 'Clean'")
expected = pd.crosstab(clean.actual_id, clean.predicted_id).reindex(
    index=range(1, 17), columns=range(1, 17), fill_value=0)
saved = pd.read_csv(folder / "clean_pca_confusion.csv", index_col=0)
np.testing.assert_array_equal(saved, expected)
assert np.trace(saved) == clean.correct.sum() == 52
print("Passed | All 256 matrix cells agree with the 64 clean PCA predictions")

"""Student 3's experiments. The validation functions only receive development data."""

import numpy as np
import pandas as pd

import demo_models
from evaluation import accuracy
from robustness import query_variants
from synthetic import split_indices


# Fix the comparison plan before using any held-out labels.
SEEDS = (11, 22, 33, 44, 55)
K_VALUES = (1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 100)
TRAIN_COUNTS = (1, 2, 4, 6, 8, 10)
SIZE_K = 8  # Valid even for the smallest gallery of 16 images.


def validation_runs(X, y, candidates=K_VALUES, seeds=SEEDS, n_val=2,
                    train_counts=TRAIN_COUNTS, size_k=SIZE_K, models=demo_models):
    """Compare k and training sizes on development images (n, d) and IDs (n,).

    Return three tables with one row per split and k, per split and size,
    and per split and image. The test set is excluded from this interface.
    """
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),):
        raise ValueError("Use one ID per image row.")
    if not candidates or not seeds or not train_counts:
        raise ValueError("Supply k values, split seeds and training sizes.")
    k_rows, size_rows, membership = [], [], []
    for seed in seeds:
        pool, val = split_indices(y, n_val, seed)
        if min(train_counts) < 1 or max(train_counts) > pool.shape[1]:
            raise ValueError("A requested training size falls outside this split.")
        for row in pool:
            for rank, i in enumerate(row, start=1):
                membership.append((seed, i, y[i], "train", rank))
        for i in val:
            membership.append((seed, i, y[i], "validation", 0))

        # Fit once per split. The first k directions are shared by all larger k.
        train = pool.ravel()
        model = models.fit_pca(X[train], max(candidates))
        for k in candidates:
            gallery = models.project(X[train], model, k)
            queries = models.project(X[val], model, k)
            pred = models.predict(gallery, y[train], queries)
            k_rows.append((seed, k, accuracy(y[val], pred)))

        # Hold validation images and k fixed. Re-learn PCA for EACH smaller
        # gallery so that discarded training images cannot affect the mean.
        for count in train_counts:
            subset = pool[:, :count].ravel()
            small_model = models.fit_pca(X[subset], size_k)
            gallery = models.project(X[subset], small_model, size_k)
            queries = models.project(X[val], small_model, size_k)
            pred = models.predict(gallery, y[subset], queries)
            size_rows.append((seed, count, size_k, accuracy(y[val], pred)))

    k_runs = pd.DataFrame(k_rows, columns=["seed", "k", "accuracy"])
    size_runs = pd.DataFrame(size_rows, columns=["seed", "images_per_id", "k", "accuracy"])
    splits = pd.DataFrame(membership, columns=["seed", "dev_row", "id", "role", "train_rank"])
    return k_runs, size_runs, splits


def summarize(runs, parameter):
    """Group validation scores by one setting and report mean and sample SD."""
    groups = runs.groupby(parameter)["accuracy"]
    return groups.agg(["mean", "std", "count"]).reset_index()


def predict_conditions(X_train, y_train, X_query, image_shape, k, models=demo_models):
    """Predict all planned conditions with one frozen k, without query labels.

    Inputs have shapes (n, d), (n,), (q, d). Each returned row holds one
    query index, condition, method and predicted ID. Only queries are altered.
    """
    model = models.fit_pca(X_train, k)
    gallery = models.project(X_train, model, k)
    predictions = []
    for name, pixels in query_variants(X_query, image_shape).items():
        raw = models.predict(X_train, y_train, pixels)
        coords = models.project(pixels, model, k)
        pca = models.predict(gallery, y_train, coords)
        for method, guesses in [("Pixels", raw), ("PCA", pca)]:
            if np.shape(guesses) != (len(X_query),):
                raise ValueError("The classifier must return one ID per query.")
            for i, guess in enumerate(guesses):
                predictions.append((name, method, i, guess))
    columns = ["condition", "method", "test_row", "predicted_id"]
    return pd.DataFrame(predictions, columns=columns)


def score_predictions(predictions, y_test):
    """Score already-frozen predictions. This is the first use of test IDs.

    Return individual comparisons and a table of condition-level scores.
    Positive drop_pp means lower accuracy than the same method on clean data.
    """
    y_test = np.asarray(y_test)
    if y_test.ndim != 1 or not len(y_test):
        raise ValueError("Supply a nonempty vector of test IDs.")
    details = predictions.copy()
    details["actual_id"] = y_test[details["test_row"].to_numpy()]
    details["correct"] = details["actual_id"] == details["predicted_id"]
    rows = []
    for (name, method), part in details.groupby(["condition", "method"], sort=False):
        if not np.array_equal(np.sort(part["test_row"]), np.arange(len(y_test))):
            raise ValueError("Each condition needs one prediction per test image.")
        score = accuracy(part["actual_id"], part["predicted_id"])
        rows.append((name, method, part["correct"].sum(), len(part), score))
    results = pd.DataFrame(rows, columns=["condition", "method", "correct", "total", "accuracy"])
    clean = results[results["condition"] == "Clean"].set_index("method")["accuracy"]
    results["drop_pp"] = 100 * (results["method"].map(clean) - results["accuracy"])
    return details, results

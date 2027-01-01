import numpy as np


def _label_vectors(y_true, y_pred):
    """Convert two nonempty, equal-length ID lists or arrays to shape (n,)."""
    # Convert lists to arrays so == compares individual pairs of IDs.
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Comparing (n, 1) with (n,) would compare every ID with every other ID.
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Both inputs must be one-dimensional, with shape (n,).")
    if y_true.size != y_pred.size:
        raise ValueError("Both inputs must have the same number of labels.")
    if y_true.size == 0:
        raise ValueError("Supply at least one pair of labels.")
    return y_true, y_pred


def accuracy(y_true, y_pred):
    """Return the fraction of correct person IDs as a float from 0.0 to 1.0.

    y_true holds the known IDs and y_pred holds the classifier's guesses.
    Both inputs must be lists or arrays of shape (n,), one ID per image.
    The IDs at position i must refer to the same image in both inputs.
    """
    y_true, y_pred = _label_vectors(y_true, y_pred)
    matches = y_true == y_pred  # Shape (n,), one True or False per image.
    # The mean counts True as 1 and False as 0, then divides the sum by n.
    return float(matches.mean())


def error_rate(y_true, y_pred):
    """Return the fraction of wrong IDs for two aligned label vectors (n,).

    One wrong prediction in four gives 0.25, which displays as 25%.
    """
    y_true, y_pred = _label_vectors(y_true, y_pred)
    # Each mismatch contributes 1. The mean divides the error count by n.
    return float((y_true != y_pred).mean())


def misclassified_indices(y_true, y_pred):
    """Return the zero-based positions of wrong guesses in two vectors (n,).

    The result is an integer array of shape (number_of_errors,). For example,
    a mistake only on the third image gives [2]. All correct gives shape (0,).
    """
    y_true, y_pred = _label_vectors(y_true, y_pred)
    # flatnonzero returns the positions where the comparison is True.
    return np.flatnonzero(y_true != y_pred)


def select_k(k_values, validation_means):
    """Return the smallest k with the highest mean validation accuracy.

    Provide matching one-dimensional sequences. No final test data enters
    this function. Equal scores can differ by tiny floating-point errors.
    """
    k_values = np.asarray(k_values)
    scores = np.asarray(validation_means, dtype=float)
    if k_values.ndim != 1 or scores.shape != k_values.shape or not len(scores):
        raise ValueError("Supply equal, nonempty vectors of k values and scores.")
    if not np.issubdtype(k_values.dtype, np.integer) or np.any(k_values < 1):
        raise ValueError("Every k must be a positive integer.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Accuracy must be a finite fraction between 0 and 1.")
    tied = np.isclose(scores, scores.max(), atol=1e-12, rtol=0)
    return int(k_values[tied].min())


def confusion_matrix(y_true, y_pred):
    """Return sorted IDs and counts. Rows are actual IDs, columns are guesses."""
    actual, guesses = _label_vectors(y_true, y_pred)
    ids = np.union1d(actual, guesses)
    index = {person: i for i, person in enumerate(ids)}
    counts = np.zeros((len(ids), len(ids)), dtype=int)
    for person, guess in zip(actual, guesses):
        counts[index[person], index[guess]] += 1
    return ids, counts

"""Small stand-ins for teammates, used only to run the synthetic exercises.

Replace these three functions through an adapter when the team code arrives.
Rows represent images in all three functions.
"""

import numpy as np


def fit_pca(X_train, max_k):
    """Fit on (n, d) training rows. Return mean (d,) and basis (d, max_k)."""
    X_train = np.asarray(X_train, dtype=float)
    n, d = X_train.shape
    # Subtracting the training mean removes at least one degree of freedom.
    if not 1 <= max_k <= min(n - 1, d):
        raise ValueError("Choose max_k between 1 and min(n_train - 1, pixels).")
    mean = X_train.mean(axis=0)
    centered = X_train - mean  # Subtract the same mean image from every row.
    # Compact SVD gives centered = U @ diag(s) @ Vt.
    # The leading rows of Vt are orthonormal directions in pixel space.
    _, s, Vt = np.linalg.svd(centered, full_matrices=False)
    tolerance = np.finfo(float).eps * max(n, d) * s[0]
    if s[max_k - 1] <= tolerance:
        raise ValueError("Requested more components than the numerical rank.")
    return mean, Vt[:max_k].T


def project(X, model, k):
    """Map (q, d) pixels to (q, k) coordinates using a fitted training model."""
    mean, basis = model
    if not 1 <= k <= basis.shape[1]:
        raise ValueError("k exceeds the fitted basis or is less than one.")
    # Each coordinate is a dot product with one eigenface.
    return (np.asarray(X) - mean) @ basis[:, :k]


def predict(X_train, y_train, X_query):
    """Return (q,) nearest IDs from (n, p) training and (q, p) query rows.

    The p columns may be raw pixels or PCA coordinates. Ties use the first
    training row. Taking a square root would leave the nearest row unchanged.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_query = np.asarray(X_query, dtype=float)
    if X_train.ndim != 2 or X_query.ndim != 2 or X_train.shape[1] != X_query.shape[1]:
        raise ValueError("Use two matrices with the same number of columns.")
    if len(X_train) == 0 or y_train.shape != (len(X_train),):
        raise ValueError("Supply one ID per training row and at least one row.")
    guesses = []
    for query in X_query:
        # Sum over the p features, leaving one squared distance per training row.
        squared_distances = np.sum((X_train - query)**2, axis=1)
        guesses.append(y_train[np.argmin(squared_distances)])
    return np.array(guesses, dtype=y_train.dtype)

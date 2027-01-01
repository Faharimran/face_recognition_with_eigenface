"""Generate small grayscale patterns for checking the evaluation code.

These are mathematical drawings. No photographs, trained models or downloads
are involved. All images are stored as rows, with pixels in [0, 1].
"""

import numpy as np


IMAGE_SHAPE = (24, 20)  # Height, width
DATA_SEED = 31415


def make_faces(people=16, development=12, held_out=4, seed=DATA_SEED):
    """Return X_dev, y_dev, X_test, y_test for a closed-set simulation.

    Each ID has 'development' images for training/validation and 'held_out'
    separate images for the final check. For n images, X has shape (n, 480)
    and y has shape (n,). IDs are integers from 1 to 'people'.
    """
    if min(people, development, held_out) < 1:
        raise ValueError("Each count must be positive.")
    rng = np.random.default_rng(seed)
    height, width = IMAGE_SHAPE
    # Each grid has shape (height, width). The origin is at the center.
    y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    dev, test = [], []
    for _ in range(people):
        # Identity-specific features stay fixed across all views of this ID.
        radius = rng.uniform(0.63, 0.79)
        tone = rng.uniform(0.55, 0.78)
        spacing = rng.uniform(0.20, 0.38)
        fringe = rng.uniform(-0.74, -0.46)
        slope = rng.uniform(-0.30, 0.30)
        mouth_width = rng.uniform(0.18, 0.40)
        nose = rng.uniform(-0.09, 0.09)

        for view in range(development + held_out):
            # Each exposure has small alignment, expression and lighting changes.
            u = x - rng.normal(0, 0.036)
            v = y - rng.normal(0, 0.033)
            inside = (u / radius)**2 + (v / 0.92)**2 <= 1
            image = np.where(inside, tone - 0.08 * u**2, 0.12)
            image[inside & (v < fringe + slope * u)] = 0.19
            # Smooth dark blobs form the eyes, nose and mouth.
            for center in (-spacing, spacing):
                image -= 0.48 * np.exp(-((u - center) / 0.12)**2 - ((v + 0.19) / 0.085)**2)
            image -= 0.18 * np.exp(-((u - nose) / 0.08)**2 - ((v - 0.09) / 0.16)**2)
            smile = 0.45 - rng.uniform(-0.2, 0.8) * u**2
            image -= 0.37 * np.exp(-(u / mouth_width)**4 - ((v - smile) / 0.07)**2)
            image += rng.normal(0, 0.05) + u * rng.normal(0, 0.045)
            image += rng.normal(0, 0.035, IMAGE_SHAPE)
            pixels = np.clip(image, 0, 1).ravel()  # Read rows from top to bottom.

            # Reserve images by view number before doing any model comparisons.
            if view < development:
                dev.append(pixels)
            else:
                test.append(pixels)

    ids = np.arange(1, people + 1)
    return (np.array(dev), np.repeat(ids, development),
            np.array(test), np.repeat(ids, held_out))


def split_indices(labels, n_val, seed):
    """Shuffle each ID separately, returning train rows and validation indices.

    This helper expects equal counts per ID. The training array has shape
    (people, available_per_ID). Its first m columns give a nested subset
    with m training images per ID. Validation indices form a flat vector.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("Supply a nonempty vector of development labels.")
    ids, counts = np.unique(labels, return_counts=True)
    if np.any(counts != counts[0]) or not 1 <= n_val < counts[0]:
        raise ValueError("Use balanced IDs and leave at least one training image per ID.")
    rng = np.random.default_rng(seed)
    shuffled = []
    for person in ids:
        index = np.flatnonzero(labels == person)
        shuffled.append(rng.permutation(index))
    rows = np.array(shuffled)
    return rows[:, n_val:], rows[:, :n_val].ravel()

"""Operate on grayscale images in [0, 1], either (h, w) or (n, h, w)."""

import numpy as np


def brightness(images, factor):
    """Multiply every intensity by a nonnegative factor and clip to [0, 1]."""
    if not np.isfinite(factor) or factor < 0:
        raise ValueError("Brightness must be finite and nonnegative.")
    return np.clip(np.asarray(images, dtype=float) * factor, 0, 1)


def occlude(images, fraction, position="middle"):
    """Cover a horizontal band with black. Return a copy of the same shape.

    The requested share of image height is rounded to the nearest whole row.
    A full-width band covers the same share of the total pixel area.
    """
    masked = np.array(images, dtype=float, copy=True)
    if masked.ndim not in (2, 3) or not 0 <= fraction <= 1:
        raise ValueError("Use a grayscale image or batch and a fraction in [0, 1].")
    height = masked.shape[-2]
    rows = round(height * fraction)
    starts = {"top": 0, "middle": (height - rows) // 2, "bottom": height - rows}
    if position not in starts:
        raise ValueError("Choose top, middle or bottom.")
    start = starts[position]
    masked[..., start:start + rows, :] = 0.0
    return masked


def query_variants(X, image_shape):
    """Return preplanned query matrices. Every value has shape (n, pixels)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(image_shape) != 2 or np.prod(image_shape) != X.shape[1]:
        raise ValueError("Supply (n, h*w) rows and the matching (h, w).")
    if not np.isfinite(X).all() or np.any((X < 0) | (X > 1)):
        raise ValueError("Normalize grayscale intensities to [0, 1] first.")
    images = X.reshape(len(X), *image_shape)
    variants = {"Clean": X.copy()}
    for factor in (0.50, 0.75, 1.25, 1.50):
        variants[f"Light x{factor:.2f}"] = brightness(images, factor).reshape(X.shape)
    for position in ("top", "middle", "bottom"):
        for fraction in (0.25, 0.50):
            name = f"{position.title()} {fraction:.0%}"
            variants[name] = occlude(images, fraction, position).reshape(X.shape)
    return variants

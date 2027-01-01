"""Reproduce the full synthetic study with python run_phase1.py."""

import os
from pathlib import Path

# Small matrices run efficiently on one BLAS thread. Set before loading NumPy.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from evaluation import select_k, confusion_matrix
from experiments import validation_runs, summarize, predict_conditions, score_predictions
from figures import save_figures
from synthetic import make_faces, IMAGE_SHAPE


def run(output):
    """Write all synthetic data, scores and plots to a folder. Return chosen k."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    X_dev, y_dev, X_test, y_test = make_faces()

    # 1. The development pool is the ONLY input to these comparisons.
    k_runs, size_runs, splits = validation_runs(X_dev, y_dev)
    k_summary = summarize(k_runs, "k")
    size_summary = summarize(size_runs, "images_per_id")
    size_summary["k"] = size_runs["k"].iloc[0]

    # 2. Freeze the choice before passing any held-out image to the model.
    best_k = select_k(k_summary["k"], k_summary["mean"])
    k_summary["selected"] = k_summary["k"] == best_k
    k_summary.to_csv(output / "validation_k.csv", index=False)
    print(f"Synthetic validation selected k = {best_k}")

    # 3. Refit once using the full development pool. Neither training nor
    # prediction has access to the true identities of the test images.
    predictions = predict_conditions(X_dev, y_dev, X_test, IMAGE_SHAPE, best_k)

    # 4. Use held-out labels for scoring and error analysis only.
    details, results = score_predictions(predictions, y_test)
    clean = details[(details["condition"] == "Clean") & (details["method"] == "PCA")]
    ids, counts = confusion_matrix(clean["actual_id"], clean["predicted_id"])
    matrix = pd.DataFrame(counts, index=ids, columns=ids)
    matrix.to_csv(output / "clean_pca_confusion.csv", index_label="actual_id")

    np.savez_compressed(output / "synthetic_images.npz", X_dev=X_dev, y_dev=y_dev,
                        X_test=X_test, y_test=y_test, image_shape=IMAGE_SHAPE)
    splits.to_csv(output / "split_membership.csv", index=False)
    k_runs.to_csv(output / "validation_k_runs.csv", index=False)
    size_runs.to_csv(output / "training_size_runs.csv", index=False)
    size_summary.to_csv(output / "training_size.csv", index=False)
    results.to_csv(output / "test_conditions.csv", index=False)
    details.to_csv(output / "test_predictions.csv", index=False)
    save_figures(output, k_summary, size_summary, results, matrix, X_test, IMAGE_SHAPE)
    print(results[results["condition"] == "Clean"].to_string(index=False))
    print("Synthetic checks only. Results written to", output)
    return best_k


if __name__ == "__main__":
    run(Path(__file__).resolve().parent / "synthetic_results")

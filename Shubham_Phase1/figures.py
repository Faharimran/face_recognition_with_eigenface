"""Generate the figures from measured synthetic results, without a desktop."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from robustness import query_variants


INK = "#162E46"
BLUE = "#2363A5"
TEAL = "#00796E"
ORANGE = "#BD5226"
GRID = "#DDE6EB"


def validation_chart(table, column, xlabel, title):
    """Plot one mean per setting with whiskers of one sample standard deviation."""
    x = table[column].to_numpy()
    mean, sd = table["mean"].to_numpy(), table["std"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.subplots_adjust(left=0.10, right=0.96, top=0.80, bottom=0.23)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=INK, pad=15)
    ax.text(1, 1.10, "SYNTHETIC   /   VALIDATION", transform=ax.transAxes,
            ha="right", fontsize=8, color=TEAL, weight="bold")
    ax.errorbar(x, mean, yerr=sd, color=BLUE, marker="o", markersize=5,
                ecolor="#82A3C1", capsize=3, linewidth=1.8, label="Mean ± 1 SD")
    if column == "k":
        # A logarithmic axis keeps 1, 2 and 3 visually separate.
        ax.set_xscale("log")
        selected = table[table["selected"]].iloc[0]
        ax.scatter(selected["k"], selected["mean"], color=ORANGE, s=60, zorder=5,
                   label=f"Selected k = {int(selected['k'])}")
    ax.set_xticks(x, labels=[str(i) for i in x])
    ax.minorticks_off()
    ax.set_xlabel(xlabel, labelpad=7)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=INK)
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=9)
    return fig


def save_figures(folder, k_scores, sizes, results, matrix, X_test, image_shape):
    """Save two validation charts, condition comparisons, examples and errors."""
    fig = validation_chart(k_scores, "k", "Number of eigenfaces k  (log scale)",
                           "Accuracy by component count")
    fig.savefig(folder / "accuracy_by_k.png", dpi=180)
    plt.close(fig)
    fixed_k = int(sizes["k"].iloc[0])
    fig = validation_chart(sizes, "images_per_id", "Training images per ID",
                           f"Gallery size at fixed k = {fixed_k}")
    fig.savefig(folder / "accuracy_by_size.png", dpi=180)
    plt.close(fig)

    names = results["condition"].drop_duplicates().tolist()
    scores = results.pivot(index="condition", columns="method", values="accuracy").loc[names]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.subplots_adjust(left=0.18, right=0.94, top=0.83, bottom=0.12)
    fig.text(0.055, 0.92, "Accuracy under changed conditions", size=14,
             weight="bold", color=INK)
    fig.text(0.95, 0.925, "SYNTHETIC   /   HELD OUT", ha="right", color=TEAL,
             weight="bold", size=8)
    for method, offset, color in [("PCA", -0.17, TEAL), ("Pixels", 0.17, BLUE)]:
        ax.barh(y + offset, scores[method], height=0.30, color=color, label=method)
    ax.set_yticks(y, labels=names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=INK)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    fig.savefig(folder / "robustness.png", dpi=180)
    plt.close(fig)

    # The same query is transformed for each thumbnail so only one thing varies.
    variants = query_variants(X_test[:1], image_shape)
    fig, axes = plt.subplots(2, 6, figsize=(9.6, 3.9))
    fig.subplots_adjust(left=0.035, right=0.965, top=0.79, bottom=0.06,
                        hspace=0.36, wspace=0.1)
    fig.text(0.045, 0.91, "One query under 11 conditions", size=15, color=INK, weight="bold")
    fig.text(0.95, 0.915, "SYNTHETIC   /   TEST ROW 0", ha="right",
             color=TEAL, size=9, weight="bold")
    # Keep the lighting examples together and the mask examples together.
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i == 5:
            ax.text(0.5, 0.52, "Light factors\nscale every\npixel.", color=INK,
                    ha="center", va="center", fontsize=10, linespacing=1.4)
            continue
        name = names[i if i < 5 else i - 1]
        ax.imshow(variants[name].reshape(image_shape), cmap="gray",
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, size=10, color=INK)
    fig.savefig(folder / "query_examples.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.6))
    fig.subplots_adjust(left=0.14, right=0.95, top=0.83, bottom=0.14)
    fig.text(0.5, 0.94, "Clean PCA predictions by ID", ha="center",
             size=14, weight="bold", color=INK)
    fig.text(0.5, 0.89, "SYNTHETIC   /   HELD OUT   /   COUNTS",
             ha="center", size=8, color=TEAL, weight="bold")
    values = matrix.to_numpy()
    maximum = max(1, values.max())
    ax.imshow(values, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest")
    for row, col in zip(*np.nonzero(values)):
        value = values[row, col]
        ax.text(col, row, str(value), ha="center", va="center",
                color="white" if value > maximum * 0.55 else INK, size=9)
    ax.set_xticks(range(len(matrix)), labels=matrix.columns)
    ax.set_yticks(range(len(matrix)), labels=matrix.index)
    ax.tick_params(length=0, colors=INK, labelsize=8)
    ax.set_xlabel("Predicted ID")
    ax.set_ylabel("Actual ID")
    ax.spines[:].set_visible(False)
    fig.savefig(folder / "confusion_matrix.png", dpi=180)
    plt.close(fig)

"""Static report figures (never displayed by the application)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

from .config import CONTINUOUS, PATHS

SATISFIED, DISSATISFIED = "#2a78d6", "#9F1239"
CLASS_NAMES = ["Neutral or dissatisfied", "Satisfied"]
INK, MUTED = "#292124", "#62545a"
ROSE = LinearSegmentedColormap.from_list("rose", ["#fff8fa", "#e9a3b5", "#9F1239"])
DIVERGING = LinearSegmentedColormap.from_list("div", [DISSATISFIED, "#f0efec", SATISFIED])

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "axes.edgecolor": "#d9d2d4",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "grid.color": "#eee8ea",
        "legend.frameon": False,
    }
)


def _save(fig, name):
    fig.savefig(PATHS["figures"] / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def _heatmap(ax, table, cmap, vmin, vmax, labels):
    """Draw a labelled matrix; ``labels`` has the same shape as ``table``."""
    ax.imshow(table, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            level = (table.iloc[i, j] - vmin) / (vmax - vmin)
            ax.text(j, i, labels.iloc[i, j], ha="center", va="center",
                    color="white" if level > 0.6 else INK)


def target_distribution(y):
    """Count and share of each class."""
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 1.8))
    bars = ax.barh(CLASS_NAMES, counts, height=0.55, color=[DISSATISFIED, SATISFIED])
    ax.bar_label(bars, [f"{n:,} ({n / len(y):.1%})" for n in counts], padding=4)
    ax.set_title("Target distribution (Train)")
    ax.set_xlim(0, counts.max() * 1.3)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    _save(fig, "target_distribution")


def continuous_distributions(train):
    """Histograms of the four continuous variables."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
    for ax, name in zip(axes, CONTINUOUS):
        ax.hist(train[name], bins=40, color=DISSATISFIED, edgecolor="white", linewidth=0.4)
        ax.set_title(name, fontsize=9)
        if "Delay" in name:
            ax.set_yscale("log")
    axes[0].set_ylabel("Passengers (log scale for delays)", fontsize=8)
    fig.tight_layout()
    _save(fig, "continuous_distributions")


def ratings_by_class(ratings, y):
    """Mean of the applicable ratings (1-5) in each class."""
    means = ratings.groupby(y).mean().T
    means = means.loc[(means[1] - means[0]).sort_values().index]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.hlines(means.index, means[0], means[1], color="#d9d2d4", linewidth=2)
    for value, color in ((0, DISSATISFIED), (1, SATISFIED)):
        ax.scatter(means[value], means.index, s=50, color=color, zorder=3,
                   label=CLASS_NAMES[value], edgecolor="white")
    ax.set_xlabel("Mean rating, zeros (not applicable) excluded")
    ax.set_title("Service ratings by class (Train)")
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
    _save(fig, "ratings_by_class")


def correlation_heatmap(correlation):
    """Heatmap of the correlation matrix of the 23 features."""
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(correlation, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation)), correlation.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(correlation)), correlation.columns, fontsize=7)
    ax.set_title("Spearman correlation (Train)")
    fig.colorbar(image, shrink=0.7)
    _save(fig, "correlation_spearman")


def travel_wifi_heatmap(train, y):
    """Key figure: satisfaction depends on wifi and type of travel together."""
    keys = [train["Type of Travel"], train["Inflight wifi service"]]
    rate = y.groupby(keys).mean().unstack()
    count = y.groupby(keys).size().unstack()
    labels = rate.map("{:.0%}".format) + "\nn=" + count.map("{:,}".format)
    fig, ax = plt.subplots(figsize=(8, 2.4))
    _heatmap(ax, rate, ROSE, 0, 1, labels)
    ax.set_xlabel("Inflight wifi rating (0 = not applicable)")
    ax.set_title("Observed satisfaction rate (Train)")
    _save(fig, "satisfaction_by_travel_and_wifi")


def model_comparison(comparison):
    """Train and Validation F1 of each selected configuration."""
    table = comparison.sort_values("f1")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.scatter(table.f1_train, table.model, s=50, facecolor="white",
               edgecolor=MUTED, label="Train", zorder=3)
    ax.scatter(table.f1, table.model, s=50, color=DISSATISFIED, label="Validation", zorder=4)
    ax.hlines(table.model, table.f1, table.f1_train, color="#d9d2d4", linewidth=2)
    for row in table.itertuples():
        ax.annotate(f"{row.f1:.4f}", (row.f1, row.model), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlim(min(table.f1) - 0.03, 1.005)
    ax.set_xlabel("F1-score (the gap measures overfitting)")
    ax.set_title("Best configuration of each model")
    ax.grid(axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2)
    _save(fig, "model_comparison")


def confusion(matrix):
    """Counts and row shares of the 2x2 confusion matrix."""
    table = pd.DataFrame(matrix, index=CLASS_NAMES, columns=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(5, 2.8))
    share = table.div(table.sum(axis=1), axis=0)
    labels = table.map("{:,}".format) + "\n" + share.map("{:.1%}".format)
    _heatmap(ax, share, ROSE, 0, 1, labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (Test)")
    _save(fig, "confusion_matrix_test")


def learning_curve(table):
    """F1 on training and held-out folds by training size."""
    fig, ax = plt.subplots(figsize=(6, 3))
    for column, color, name in (("f1_train", MUTED, "Train folds"),
                                ("f1_cv", DISSATISFIED, "Held-out folds")):
        ax.plot(table.train_rows, table[column], color=color, linewidth=2, marker="o", label=name)
        ax.annotate(f"{table[column].iloc[-1]:.3f}", (table.train_rows.iloc[-1], table[column].iloc[-1]),
                    xytext=(7, 0), textcoords="offset points", va="center")
    ax.set_xlabel("Training passengers")
    ax.set_ylabel("F1-score")
    ax.set_title("Learning curve of the final model")
    ax.grid(axis="y")
    ax.legend(loc="center right")
    _save(fig, "learning_curve")


def importance(table):
    """Horizontal bars of the F1 lost per shuffled variable."""
    table = table.sort_values("f1_drop")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(table.feature, table.f1_drop, height=0.6, color=DISSATISFIED)
    ax.set_xlabel("F1 lost when the variable is shuffled (Validation)")
    ax.set_title("Permutation importance")
    ax.grid(axis="x")
    _save(fig, "permutation_importance")

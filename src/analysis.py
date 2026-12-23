"""Data quality, leakage checks and exploratory analysis.

Exploration (figures, correlations, feature relevance) uses Train only.
Validation and Test are opened here only for quality and overlap checks.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import plots
from .config import (
    CATEGORIES,
    CONFIG,
    CONTINUOUS,
    NEGATIVE,
    NUMERIC,
    PATHS,
    POSITIVE,
    RATINGS,
    RAW_COLUMNS,
    SEED,
    TARGET,
)
from .data import split_xy
from .preprocessing import make_encoder


def invalid_values(frame: pd.DataFrame) -> int:
    """Count values outside the domains declared in the configuration."""
    count = int((~frame[TARGET].isin([POSITIVE, NEGATIVE])).sum())
    for name, levels in CATEGORIES.items():
        count += int((~frame[name].isin(levels)).sum())
    for name in RATINGS:
        count += int((~frame[name].isin(range(6))).sum())
    for name, (low, high) in CONTINUOUS.items():
        count += int((~frame[name].between(low, high)).sum())
    return count


def audit_data(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check each split and the separation between splits."""
    rows = [
        {
            "split": name,
            "rows": len(frame),
            "missing_values": int(frame.isna().sum().sum()),
            "invalid_values": invalid_values(frame),
            "duplicate_ids": int(frame["id"].duplicated().sum()),
            "duplicate_passengers": int(frame.duplicated(RAW_COLUMNS).sum()),
            "all_ratings_zero": int((frame[RATINGS] == 0).all(axis=1).sum()),
            "satisfied_rate": (frame[TARGET] == POSITIVE).mean(),
        }
        for name, frame in splits.items()
    ]
    everyone = pd.concat(splits, names=["split"]).reset_index("split")
    rows.append(
        {
            "split": "all together",
            "rows": len(everyone),
            "missing_values": int(everyone.isna().sum().sum()),
            "invalid_values": invalid_values(everyone),
            # Any duplicate beyond the per-split ones is shared between splits.
            "duplicate_ids": int(everyone["id"].duplicated().sum()),
            "duplicate_passengers": int(everyone.duplicated(RAW_COLUMNS).sum()),
            "all_ratings_zero": int((everyone[RATINGS] == 0).all(axis=1).sum()),
            "satisfied_rate": (everyone[TARGET] == POSITIVE).mean(),
        }
    )
    audit = pd.DataFrame(rows)
    audit.to_csv(PATHS["metrics"] / "data_quality.csv", index=False)
    return audit


def explore_train(train: pd.DataFrame) -> None:
    """Write the descriptive tables and figures used to justify the choices."""
    out = PATHS["metrics"]
    X, y = split_xy(train)
    encoded = make_encoder().fit_transform(X)

    train[NUMERIC].describe().T.to_csv(out / "descriptive_statistics.csv")

    # Zero is "not applicable": compare its satisfaction rate with real ratings.
    by_rating = pd.DataFrame({n: y.groupby(train[n]).mean() for n in RATINGS}).T
    by_rating.columns = [f"satisfied_rate_rating_{c}" for c in by_rating]
    by_rating.insert(0, "zero_count", (train[RATINGS] == 0).sum())
    by_rating.to_csv(out / "ratings_and_zero.csv", index_label="service")

    correlation = encoded.corr(method="spearman")
    correlation.to_csv(out / "correlation_spearman.csv")

    # Three complementary views of relevance; no feature is removed from them.
    discrete = [c not in CONTINUOUS for c in encoded]
    sparse = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            l1_ratio=1.0,
            C=CONFIG["analysis"]["l1_strength"],
            solver="liblinear",
            random_state=SEED,
        ),
    ).fit(encoded, y)
    pd.DataFrame(
        {
            "mutual_information": mutual_info_classif(
                encoded, y, discrete_features=discrete, random_state=SEED,
                n_jobs=CONFIG["n_jobs"],
            ),
            "l1_coefficient": sparse[-1].coef_[0],
        },
        index=encoded.columns,
    ).sort_values("mutual_information", ascending=False).to_csv(
        out / "feature_relevance.csv", index_label="feature"
    )

    pca = PCA().fit(StandardScaler().fit_transform(train[list(CONTINUOUS)]))
    pd.DataFrame(
        pca.components_,
        columns=list(CONTINUOUS),
        index=[f"PC{i}" for i in range(1, 5)],
    ).assign(
        explained_variance=pca.explained_variance_ratio_,
        cumulative=np.cumsum(pca.explained_variance_ratio_),
    ).to_csv(out / "pca_continuous.csv", index_label="component")

    plots.target_distribution(y)
    plots.continuous_distributions(train)
    plots.ratings_by_class(train[RATINGS].where(train[RATINGS] > 0), y)
    plots.correlation_heatmap(correlation)
    plots.travel_wifi_heatmap(train, y)

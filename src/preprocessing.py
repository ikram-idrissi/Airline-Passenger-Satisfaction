"""Preprocessing shared by training and inference.

The steps live inside the saved scikit-learn pipeline, so the application cannot
apply a different transformation from the one learned on Train.

1. ``make_encoder``: 22 raw columns -> 23 features in the configured order.
2. ``make_adapter``: optional treatment needed by some model families
   (0 = "not applicable" made explicit, standardised continuous variables).
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORIES, CONTINUOUS, FEATURE_ORDER, NUMERIC, RATINGS


def make_encoder() -> ColumnTransformer:
    """One-hot encode the nominal columns; numbers pass through unchanged."""
    encoder = OneHotEncoder(
        categories=list(CATEGORIES.values()),
        drop="first",
        handle_unknown="error",
        sparse_output=False,
        dtype=int,
    )
    return ColumnTransformer(
        [("numeric", "passthrough", NUMERIC), ("nominal", encoder, list(CATEGORIES))],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def make_adapter(*, scale: bool, zero_as_na: bool) -> ColumnTransformer | str:
    """Adapt the 23 features to a model family; "passthrough" if nothing is needed.

    With ``zero_as_na``, a 0 rating becomes the median of the applicable ratings
    and a separate indicator records that the service was not applicable. A
    distance or a linear weight then no longer reads 0 as "worse than 1".
    """
    if not scale and not zero_as_na:
        return "passthrough"
    ratings = (
        SimpleImputer(missing_values=0, strategy="median", add_indicator=True)
        if zero_as_na
        else "passthrough"
    )
    nominal = [c for c in FEATURE_ORDER if c not in NUMERIC]
    return ColumnTransformer(
        [
            ("continuous", StandardScaler() if scale else "passthrough", list(CONTINUOUS)),
            ("ratings", ratings, RATINGS),
            ("nominal", "passthrough", nominal),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

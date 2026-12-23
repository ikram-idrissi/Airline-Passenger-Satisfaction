"""Prediction for new passengers with the saved pipeline (no training code)."""

import json
import math
from numbers import Real

import joblib
import pandas as pd
import sklearn

from .config import CATEGORIES, CONTINUOUS, NEGATIVE, PATHS, POSITIVE, RATINGS, RAW_COLUMNS

# Presentation only. The internal class groups neutral AND dissatisfied
# passengers; the model cannot tell them apart.
DISPLAY = {POSITIVE: "Satisfied", NEGATIVE: "Dissatisfied"}


def load_model():
    """Load the official model after checking its library version and schema."""
    metadata = json.loads(PATHS["metadata"].read_text(encoding="utf-8"))
    if sklearn.__version__ != metadata["sklearn_version"]:
        raise RuntimeError(
            f"The model requires scikit-learn {metadata['sklearn_version']}, "
            f"installed: {sklearn.__version__}. Run: pip install -r requirements.txt"
        )
    model = joblib.load(PATHS["model"])
    if model["encode"].get_feature_names_out().tolist() != metadata["feature_order"]:
        raise ValueError("The saved model and its metadata have different features.")
    return model


def has_rating(passenger: dict) -> bool:
    """False when all 14 services are 0, i.e. nothing was rated."""
    return any(passenger[name] != 0 for name in RATINGS)


def to_frame(passenger: dict) -> pd.DataFrame:
    """Validate one passenger and return the raw one-row model input."""
    missing = [name for name in RAW_COLUMNS if name not in passenger]
    if missing:
        raise ValueError(f"Missing fields: {missing}")
    for name, levels in CATEGORIES.items():
        if passenger[name] not in levels:
            raise ValueError(f"{name}: expected one of {levels}, got {passenger[name]!r}")
    for name, (low, high) in {**dict.fromkeys(RATINGS, (0, 5)), **CONTINUOUS}.items():
        value = passenger[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value != int(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{name}: expected an integer from {low} to {high}, got {value!r}")
    if not has_rating(passenger):
        raise ValueError("At least one service rating must be different from 0.")
    return pd.DataFrame([{name: passenger[name] for name in RAW_COLUMNS}])


def predict(model, passenger: dict) -> str:
    """Return the internal class predicted for one passenger."""
    return POSITIVE if model.predict(to_frame(passenger))[0] == 1 else NEGATIVE

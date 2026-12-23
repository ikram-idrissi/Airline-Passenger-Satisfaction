"""Encoding, feature order and "not applicable" ratings."""

import numpy as np
from sklearn.pipeline import make_pipeline

from src.config import CATEGORIES, FEATURE_ORDER, NUMERIC, RATINGS
from src.data import split_xy
from src.preprocessing import make_adapter, make_encoder
from tests.conftest import encode_by_hand

# Independent transcription of the 23 expected features.
EXPECTED = [
    "Age", "Flight Distance", "Inflight wifi service", "Departure/Arrival time convenient",
    "Ease of Online booking", "Gate location", "Food and drink", "Online boarding",
    "Seat comfort", "Inflight entertainment", "On-board service", "Leg room service",
    "Baggage handling", "Checkin service", "Inflight service", "Cleanliness",
    "Departure Delay in Minutes", "Arrival Delay in Minutes", "Gender_Male",
    "Customer Type_disloyal Customer", "Type of Travel_Personal Travel", "Class_Eco", "Class_Eco Plus",
]


def test_exact_order_of_the_23_features(model):
    assert FEATURE_ORDER == EXPECTED
    assert model["encode"].get_feature_names_out().tolist() == EXPECTED


def test_encoding_matches_raw_rows(model, validation):
    X, _ = split_xy(validation)
    encoded = model["encode"].transform(X)
    for column in EXPECTED:
        np.testing.assert_array_equal(encoded[column], encode_by_hand(X, column))


def test_target_and_identifiers_are_not_predictors(validation):
    X, _ = split_xy(validation)
    assert set(X) == set(NUMERIC) | set(CATEGORIES)
    assert not {"satisfaction", "id", "Unnamed: 0"} & set(X)


def test_zero_is_not_treated_as_the_worst_rating(validation):
    X, _ = split_xy(validation)
    adapted = make_pipeline(make_encoder(), make_adapter(scale=True, zero_as_na=True)).fit_transform(X)
    zero = X["Inflight wifi service"] == 0
    assert zero.any()
    assert (adapted.loc[zero, "Inflight wifi service"] >= 1).all()
    np.testing.assert_array_equal(adapted["missingindicator_Inflight wifi service"], zero)
    assert (adapted[RATINGS].min() >= 1).all()

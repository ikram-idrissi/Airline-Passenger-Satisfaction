"""Saved model, independent inference and rejected inputs."""

import json

import pytest

from src.config import CONFIG, NEGATIVE, PATHS, POSITIVE, RATINGS
from src.data import split_xy
from src.inference import DISPLAY, predict, to_frame
from src.training import compute_metrics, sha256
from tests.conftest import BASE


def test_model_and_data_match_metadata():
    metadata = json.loads(PATHS["metadata"].read_text(encoding="utf-8"))
    assert sha256(PATHS["model"]) == metadata["model_sha256"]
    for split, digest in metadata["data_sha256"].items():
        assert sha256(PATHS[split]) == digest


def test_single_prediction_equals_batch_prediction(model, validation):
    X, _ = split_xy(validation)
    sample = X.sample(100, random_state=CONFIG["random_state"])
    batch = [POSITIVE if value == 1 else NEGATIVE for value in model.predict(sample)]
    assert [predict(model, row) for row in sample.to_dict("records")] == batch


def test_saved_model_reproduces_validation_metrics(model, validation):
    import pandas as pd

    X, y = split_xy(validation)
    saved = pd.read_csv(PATHS["metrics"] / "validation_comparison.csv")
    metadata = json.loads(PATHS["metadata"].read_text(encoding="utf-8"))
    expected = saved[saved.params == json.dumps(metadata["params"])].iloc[0]
    for name, value in compute_metrics(y, model.predict(X)).items():
        assert value == pytest.approx(expected[name], abs=1e-12)


def test_profiles_are_predicted(model, profile):
    assert DISPLAY[predict(model, profile)] in {"Satisfied", "Dissatisfied"}


def test_field_order_does_not_matter(model, profile):
    shuffled = dict(reversed(profile.items()))
    assert predict(model, shuffled) == predict(model, profile)


@pytest.mark.parametrize(
    "change",
    [
        {"Inflight wifi service": 6},
        {"Age": 20.5},
        {"Age": float("nan")},
        {"Class": "First"},
        dict.fromkeys(RATINGS, 0),
    ],
)
def test_invalid_passengers_are_rejected(change):
    with pytest.raises(ValueError):
        to_frame({**BASE, **change})


def test_missing_field_is_rejected():
    with pytest.raises(ValueError):
        to_frame({k: v for k, v in BASE.items() if k != "Age"})

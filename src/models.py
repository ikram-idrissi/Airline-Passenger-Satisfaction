"""The four classifiers compared in the project."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import CONFIG, SEED
from .preprocessing import make_adapter, make_encoder

ESTIMATORS = {
    "Logistic Regression": LogisticRegression,
    "Decision Tree": DecisionTreeClassifier,
    "Random Forest": RandomForestClassifier,
    "K-Nearest Neighbors": KNeighborsClassifier,
}


def make_pipeline(family: str, params: dict, n_jobs: int | None = None) -> Pipeline:
    """Build an unfitted pipeline: encoding -> adaptation -> classifier."""
    params = dict(params)
    zero_as_na = params.pop("zero_as_na", False)
    estimator = ESTIMATORS[family](**params)
    if "random_state" in estimator.get_params():
        estimator.set_params(random_state=SEED)
    if family in ("Random Forest", "K-Nearest Neighbors"):
        estimator.set_params(n_jobs=n_jobs)
    scale = CONFIG["training"]["families"][family]["scale"]
    return Pipeline(
        [
            ("encode", make_encoder()),
            ("adapt", make_adapter(scale=scale, zero_as_na=zero_as_na)),
            ("model", estimator),
        ]
    )

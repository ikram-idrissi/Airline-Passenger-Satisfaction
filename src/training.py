"""Hyperparameter search, model selection and saving. Test is never read here."""

import hashlib
import json
from datetime import datetime, timezone
from math import comb

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from .config import CONFIG, FEATURE_ORDER, NEGATIVE, PATHS, POSITIVE, RAW_COLUMNS, SEED
from .models import make_pipeline

SETTINGS = CONFIG["training"]
SCORERS = ["accuracy", "precision", "recall", "f1"]


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Four project metrics; the positive class is "satisfied"."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def cross_validate_candidates(X, y) -> pd.DataFrame:
    """Score every configured candidate by stratified CV on Train.

    The complete pipeline, preprocessing included, is refitted in each fold.
    """
    folds = StratifiedKFold(SETTINGS["cv_folds"], shuffle=True, random_state=SEED)
    rows = []
    for family, spec in SETTINGS["families"].items():
        for params in spec["candidates"]:
            result = cross_validate(
                make_pipeline(family, params),
                X,
                y,
                cv=folds,
                scoring=SCORERS,
                return_train_score=True,
                n_jobs=CONFIG["n_jobs"],
            )
            row = {"family": family, "params": json.dumps(params)}
            for name in SCORERS:
                row[f"cv_{name}"] = result[f"test_{name}"].mean()
            row["cv_f1_std"] = result["test_f1"].std(ddof=1)
            row["cv_f1_train"] = result["train_f1"].mean()
            rows.append(row)
            print(f"  {family:20s} F1={row['cv_f1']:.4f}  {params}", flush=True)
    return pd.DataFrame(rows)


def mcnemar_test(y_true, first, second) -> dict:
    """Exact two-sided McNemar test of equal error rates for two paired models.

    Only passengers classified correctly by exactly one model are informative.
    If both models have the same error rate, each of these n cases favours either
    model with probability 1/2, so the smaller count follows Binomial(n, 1/2).
    Returns both counts and the p-value.
    """
    first_only = int(((first == y_true) & (second != y_true)).sum())
    second_only = int(((first != y_true) & (second == y_true)).sum())
    n = first_only + second_only
    tail = sum(comb(n, k) for k in range(min(first_only, second_only) + 1))
    return {
        "only_candidate_correct": first_only,
        "only_reference_correct": second_only,
        "p_value": min(1.0, 2 * tail / 2**n),
    }


def select_model(cv: pd.DataFrame, X, y, X_val, y_val):
    """Return (family, params, model, reference model, comparison, decision).

    Best candidate of each family by CV F1 -> best family by Validation F1 ->
    kept only if significantly better than the reference model.
    """
    fitted, rows = {}, []

    def evaluate(name, family, params):
        model = make_pipeline(family, params, n_jobs=-1).fit(X, y)
        predicted = model.predict(X_val)
        fitted[name] = (family, params, model, predicted)
        rows.append(
            {
                "model": name,
                "params": json.dumps(params),
                **compute_metrics(y_val, predicted),
                "f1_train": f1_score(y, model.predict(X)),
            }
        )

    best = cv.loc[cv.groupby("family", sort=False)["cv_f1"].idxmax()]
    for row in best.itertuples():
        evaluate(row.family, row.family, json.loads(row.params))
    reference = SETTINGS["reference"]
    evaluate("Reference (before)", reference["family"], reference["params"])

    comparison = pd.DataFrame(rows)
    contenders = comparison[comparison.model != "Reference (before)"]
    winner = contenders.sort_values(["f1", "accuracy"], ascending=False).iloc[0]
    before = comparison[comparison.model == "Reference (before)"].iloc[0]
    mcnemar = mcnemar_test(
        y_val.to_numpy(), fitted[winner.model][3], fitted["Reference (before)"][3]
    )
    improved = winner.f1 > before.f1 and mcnemar["p_value"] < SETTINGS["significance"]
    chosen = winner.model if improved else "Reference (before)"
    decision = {
        "best_candidate": winner.model,
        "best_candidate_params": json.loads(winner.params),
        "f1_gain_on_validation": float(winner.f1 - before.f1),
        "mcnemar": mcnemar,
        "reference_replaced": bool(improved),
    }
    family, params, model, _ = fitted[chosen]
    return family, params, model, fitted["Reference (before)"][2], comparison, decision


def sha256(path) -> str:
    """Return the SHA-256 fingerprint of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model(model, family, params, decision) -> None:
    """Save the only official model and the information needed to check it."""
    if "n_jobs" in model["model"].get_params():
        model.set_params(model__n_jobs=1)  # one passenger at a time in the app
    PATHS["model"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, PATHS["model"], compress=3)
    metadata = {
        "family": family,
        "params": params,
        "selection": decision,
        "classes": {"0": NEGATIVE, "1": POSITIVE},
        "raw_columns": RAW_COLUMNS,
        "feature_order": FEATURE_ORDER,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_sha256": sha256(PATHS["model"]),
        "data_sha256": {s: sha256(PATHS[s]) for s in ("train", "validation", "test")},
    }
    PATHS["metadata"].write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

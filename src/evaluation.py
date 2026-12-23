"""Diagnostics on Train/Validation and final evaluation on Test."""

import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, learning_curve

from . import plots
from .config import CATEGORIES, CONFIG, PATHS, RATINGS, SEED
from .models import make_pipeline
from .training import compute_metrics, mcnemar_test

SETTINGS = CONFIG["analysis"]
PROFILE = CONFIG["reported_profile"]
WIFI, TRAVEL = "Inflight wifi service", "Type of Travel"


def subgroup_performance(X, y, predicted) -> pd.DataFrame:
    """Metrics and error counts for groups of passengers."""
    groups = {name: X[name] for name in CATEGORIES}
    groups["Age group"] = pd.cut(X["Age"], [0, 25, 40, 60, 120], labels=["7-25", "26-40", "41-60", "61+"])
    groups["Travel x wifi"] = X[TRAVEL] + ", wifi " + X[WIFI].astype(str)
    rows = []
    for group, values in groups.items():
        for value in sorted(values.unique()):
            mask = (values == value).to_numpy()
            actual, guess = y[mask], predicted[mask]
            rows.append(
                {
                    "group": group,
                    "value": value,
                    "passengers": int(mask.sum()),
                    "actual_satisfied_rate": actual.mean(),
                    "predicted_satisfied_rate": guess.mean(),
                    **compute_metrics(actual, guess),
                    "false_positives": int(((guess == 1) & (actual == 0)).sum()),
                    "false_negatives": int(((guess == 0) & (actual == 1)).sum()),
                }
            )
    return pd.DataFrame(rows)


def similar_profiles(X, y, predicted) -> pd.DataFrame:
    """Observed satisfaction of passengers increasingly close to the profile."""
    mask = X[TRAVEL] == PROFILE[TRAVEL]
    steps = [("same type of travel", mask)]
    mask = mask & (X[WIFI] == PROFILE[WIFI])
    steps.append(("+ same wifi rating", mask))
    good = mask & (X[RATINGS] >= 4).all(axis=1)
    steps.append(("+ all 14 ratings are 4 or 5", good))
    mask = mask & (X["Class"] == PROFILE["Class"]) & (X["Customer Type"] == PROFILE["Customer Type"])
    steps.append(("+ same wifi, class and customer type", mask))
    rows = []
    for name, mask in steps:
        mask = mask.to_numpy()
        rows.append(
            {
                "similar_passengers": name,
                "count": int(mask.sum()),
                "actually_satisfied": int(y[mask].sum()),
                "actual_rate": y[mask].mean(),
                "predicted_satisfied": int(predicted[mask].sum()),
                "accuracy": (y[mask] == predicted[mask]).mean(),
            }
        )
    return pd.DataFrame(rows)


def profile_sensitivity(model) -> pd.DataFrame:
    """Change one field of the profile at a time and observe the prediction."""
    choices = {**CATEGORIES, **{name: range(6) for name in RATINGS}}
    choices["Age"] = [20, 35, 50, 65]
    choices["Flight Distance"] = [200, 800, 2000, 4000]
    choices["Departure Delay in Minutes"] = choices["Arrival Delay in Minutes"] = [0, 15, 60]
    rows = [
        {"field": field, "value": value, **PROFILE, field: value}
        for field, values in choices.items()
        for value in values
    ]
    table = pd.DataFrame(rows)
    X = table[list(PROFILE)]
    table["predicted_class"] = np.where(model.predict(X) == 1, "satisfied", "neutral or dissatisfied")
    table["model_score_satisfied"] = model.predict_proba(X)[:, 1]
    table["is_current_value"] = [PROFILE[r.field] == r.value for r in table.itertuples()]
    return table[["field", "value", "is_current_value", "predicted_class", "model_score_satisfied"]]


def hard_segment(model, X, y, X_val, y_val) -> pd.DataFrame:
    """Can any model separate the classes for personal travel with wifi = 4?

    Specialised models are trained on this segment alone. An AUC near 0.5 and an
    accuracy no better than the majority class mean the information is missing.
    """
    train = (X[TRAVEL] == PROFILE[TRAVEL]) & (X[WIFI] == PROFILE[WIFI])
    val = (X_val[TRAVEL] == PROFILE[TRAVEL]) & (X_val[WIFI] == PROFILE[WIFI])
    actual = y_val[val]
    scores = {"final model": model.predict_proba(X_val[val])[:, 1]}
    for family, params in SETTINGS["segment_models"].items():
        local = make_pipeline(family, params, n_jobs=-1).fit(X[train], y[train])
        scores[f"{family}, this segment only"] = local.predict_proba(X_val[val])[:, 1]
    rows = [{"model": "always 'neutral or dissatisfied'", "auc": 0.5, "accuracy": 1 - actual.mean(), "satisfied_found": 0}]
    for name, score in scores.items():
        guess = score > 0.5
        rows.append(
            {
                "model": name,
                "auc": roc_auc_score(actual, score),
                "accuracy": (guess == actual).mean(),
                "satisfied_found": int((guess & (actual == 1)).sum()),
            }
        )
    return pd.DataFrame(rows).assign(passengers=len(actual), actually_satisfied=int(actual.sum()))


def seed_stability(family, params, X, y, X_val, y_val) -> pd.DataFrame:
    """Repeat the comparison with the reference model for other random seeds."""
    reference = CONFIG["training"]["reference"]
    rows = []
    for seed in SETTINGS["stability_seeds"]:
        candidate, before = (
            make_pipeline(name, options, n_jobs=-1)
            .set_params(model__random_state=seed)
            .fit(X, y)
            .predict(X_val)
            for name, options in ((family, params), (reference["family"], reference["params"]))
        )
        f1 = [compute_metrics(y_val, guess)["f1"] for guess in (candidate, before)]
        rows.append(
            {
                "seed": seed,
                "f1_final": f1[0],
                "f1_reference": f1[1],
                "f1_gain": f1[0] - f1[1],
                **mcnemar_test(y_val.to_numpy(), candidate, before),
            }
        )
    return pd.DataFrame(rows)


def diagnose(model, family, params, X, y, X_val, y_val) -> None:
    """Write every diagnostic that uses Train and Validation."""
    out = PATHS["metrics"]
    predicted = model.predict(X_val)
    subgroup_performance(X_val, y_val, predicted).to_csv(out / "subgroups_validation.csv", index=False)
    similar_profiles(X_val, y_val, predicted).to_csv(out / "profile_similar_validation.csv", index=False)
    similar_profiles(X, y, model.predict(X)).to_csv(out / "profile_similar_train.csv", index=False)
    profile_sensitivity(model).to_csv(out / "profile_sensitivity.csv", index=False)
    hard_segment(model, X, y, X_val, y_val).to_csv(out / "profile_hard_segment.csv", index=False)

    if "random_state" in model["model"].get_params():
        seed_stability(family, params, X, y, X_val, y_val).to_csv(out / "seed_stability.csv", index=False)

    # Shuffling a raw column moves all its one-hot indicators together.
    drop = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="f1",
        n_repeats=SETTINGS["permutation_repeats"],
        random_state=SEED,
        n_jobs=CONFIG["n_jobs"],
    )
    table = pd.DataFrame(
        {"feature": X_val.columns, "f1_drop": drop.importances_mean, "std": drop.importances_std}
    ).sort_values("f1_drop", ascending=False)
    table.to_csv(out / "permutation_importance.csv", index=False)
    plots.importance(table)

    sizes, train_scores, cv_scores = learning_curve(
        make_pipeline(family, params), X, y, scoring="f1", train_sizes=SETTINGS["learning_curve_sizes"],
        cv=StratifiedKFold(CONFIG["training"]["cv_folds"], shuffle=True, random_state=SEED),
        n_jobs=CONFIG["n_jobs"], shuffle=True, random_state=SEED,
    )
    curve = pd.DataFrame({"train_rows": sizes, "f1_train": train_scores.mean(axis=1), "f1_cv": cv_scores.mean(axis=1)})
    curve.to_csv(out / "learning_curve.csv", index=False)
    plots.learning_curve(curve)


def evaluate_test(model, reference, X_test, y_test) -> dict:
    """Evaluate the frozen model on Test; nothing is chosen from this result.

    The reference model is evaluated too, only to report before/after figures.
    """
    out = PATHS["metrics"]
    predicted = model.predict(X_test)
    before = reference.predict(X_test)
    matrix = confusion_matrix(y_test, predicted)
    result = {
        **compute_metrics(y_test, predicted),
        "passengers": len(y_test),
        "true_negatives": int(matrix[0, 0]),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_positives": int(matrix[1, 1]),
        "reference": {
            **compute_metrics(y_test, before),
            "mcnemar": mcnemar_test(y_test.to_numpy(), predicted, before),
        },
    }
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    subgroup_performance(X_test, y_test, predicted).to_csv(out / "subgroups_test.csv", index=False)
    similar_profiles(X_test, y_test, predicted).to_csv(out / "profile_similar_test.csv", index=False)
    plots.confusion(matrix)
    return result

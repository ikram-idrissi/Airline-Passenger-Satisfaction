"""Single training entry point: python train.py

Data checks -> exploration (Train) -> stratified CV (Train) -> model selection
(Validation) -> diagnostics -> one final evaluation (Test).
"""

import json
import time

from src import plots
from src.analysis import audit_data, explore_train
from src.config import PATHS
from src.data import load_split, split_xy
from src.evaluation import diagnose, evaluate_test
from src.training import cross_validate_candidates, save_model, select_model


def main() -> None:
    start = time.perf_counter()

    def step(message):
        print(f"[{time.perf_counter() - start:5.0f}s] {message}", flush=True)

    for name in ("metrics", "figures"):
        PATHS[name].mkdir(parents=True, exist_ok=True)

    step("1/6 Data quality and separation of the splits")
    splits = {name: load_split(name) for name in ("train", "validation", "test")}
    audit = audit_data(splits)
    print(audit.to_string(index=False))
    problems = audit[["missing_values", "invalid_values", "duplicate_ids", "duplicate_passengers"]]
    if problems.to_numpy().any():
        raise SystemExit("Data quality problem: see outputs/metrics/data_quality.csv")
    X, y = split_xy(splits["train"])
    X_val, y_val = split_xy(splits["validation"])

    step("2/6 Exploration of Train")
    explore_train(splits["train"])

    step("3/6 Stratified cross-validation of the candidates (Train)")
    cv = cross_validate_candidates(X, y)
    cv.to_csv(PATHS["metrics"] / "cross_validation.csv", index=False)

    step("4/6 Model selection (Validation)")
    selected = select_model(cv, X, y, X_val, y_val)
    family, params, model, reference, comparison, decision = selected
    comparison.to_csv(PATHS["metrics"] / "validation_comparison.csv", index=False)
    plots.model_comparison(comparison)
    save_model(model, family, params, decision)
    print(comparison.drop(columns="params").round(4).to_string(index=False))
    print(json.dumps(decision, indent=2))

    step("5/6 Errors, subgroups and reported profile (Train/Validation)")
    diagnose(model, family, params, X, y, X_val, y_val)

    step("6/6 Final evaluation (Test)")
    print(json.dumps(evaluate_test(model, reference, *split_xy(splits["test"])), indent=2))
    step(f"Done. Official model: {family} {params}")


if __name__ == "__main__":
    main()

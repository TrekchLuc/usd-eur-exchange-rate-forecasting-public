"""Train and evaluate models with one shared framework, and save the results.

Usage (from the repository root):
    python -m src.train            # baseline + Machine Learning models
    python -m src.train --dl       # baseline + Deep Learning models
    python -m src.train --all

Every model is fitted on the training period, selected on the validation
period and evaluated once on the same test period. Results are written to
``experiments/results/``:
- ``metrics.csv``: one row per model (test metrics, validation MAE, time)
- ``experiments.json``: full record per model (hyperparameters, features,
  periods, seed, metrics)
- ``test_predictions.csv``: actual five-day return and the predicted return of
  every model on the test period (no prices, see ``data/README.md``)
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

import config
from src.evaluation import evaluate, improvement_over_baseline, mae
from src.features import TARGET, build_dataset, chronological_split, feature_names
from src.models.baseline import RandomWalk
from src.models.machine_learning import build_models, tune_on_validation
from src.preprocessing import clean, load_raw

METRICS_FILE = config.RESULTS_DIR / "metrics.csv"
EXPERIMENTS_FILE = config.RESULTS_DIR / "experiments.json"
PREDICTIONS_FILE = config.RESULTS_DIR / "test_predictions.csv"


def load_dataset() -> pd.DataFrame:
    """Build the model-ready dataset from the raw file."""
    return build_dataset(clean(load_raw()))


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Build the dataset from the raw file and split it chronologically."""
    dataset = load_dataset()
    train, validation, test = chronological_split(dataset)
    return train, validation, test, feature_names(dataset)


def period(df: pd.DataFrame) -> str:
    return f"{df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d}"


def make_record(
    name: str,
    family: str,
    params: dict,
    features: list[str],
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    val_pred: np.ndarray,
    test_pred: np.ndarray,
    train_time: float,
) -> dict:
    """Experiment record with test metrics and the context to reproduce it."""
    train, validation, test = splits
    return {
        "model": name,
        "family": family,
        "hyperparameters": params,
        "features": features,
        "train_period": period(train),
        "validation_period": period(validation),
        "test_period": period(test),
        "random_seed": config.RANDOM_SEED,
        "train_time_s": round(train_time, 3),
        "val_mae_return": mae(validation[TARGET], val_pred),
        "test_metrics": evaluate(test, test_pred, TARGET),
    }


def run_baseline(splits, features) -> tuple[dict, np.ndarray]:
    train, validation, test = splits
    model = RandomWalk()
    start = time.perf_counter()
    model.fit(train[features], train[TARGET])
    elapsed = time.perf_counter() - start
    record = make_record(
        "Random Walk",
        "Baseline",
        {},
        features,
        splits,
        model.predict(validation[features]),
        model.predict(test[features]),
        elapsed,
    )
    return record, model.predict(test[features])


def run_machine_learning(splits, features) -> list[tuple[dict, np.ndarray]]:
    train, validation, test = splits
    X_train, y_train = train[features], train[TARGET]
    X_val, y_val = validation[features], validation[TARGET]
    results = []
    for name, model in build_models().items():
        params, _ = tune_on_validation(
            model, config.ML_PARAM_GRIDS[name], X_train, y_train, X_val, y_val
        )
        model.set_params(**params)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        test_pred = model.predict(test[features])
        record = make_record(
            name,
            "Machine Learning",
            params,
            features,
            splits,
            model.predict(X_val),
            test_pred,
            elapsed,
        )
        results.append((record, test_pred))
        print(f"{name:<18} val MAE {record['val_mae_return']:.4f}  params {params}")
    return results


def save_results(results: list[tuple[dict, np.ndarray]], test: pd.DataFrame) -> None:
    """Write or update the result files (one entry per model name)."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    records = {}
    if EXPERIMENTS_FILE.exists():
        records = {r["model"]: r for r in json.loads(EXPERIMENTS_FILE.read_text())}
    for record, _ in results:
        records[record["model"]] = record
    EXPERIMENTS_FILE.write_text(json.dumps(list(records.values()), indent=2))

    if PREDICTIONS_FILE.exists():
        predictions = pd.read_csv(PREDICTIONS_FILE, index_col="date", parse_dates=True)
    else:
        # Only returns are saved: the raw prices may not be redistributed
        predictions = test[[TARGET]].copy()
    for record, test_pred in results:
        predictions[record["model"]] = test_pred
    predictions.to_csv(PREDICTIONS_FILE, float_format="%.6f")

    baseline = records["Random Walk"]["test_metrics"]
    rows = []
    for r in records.values():
        m = r["test_metrics"]
        rows.append(
            {
                "model": r["model"],
                "family": r["family"],
                **m,
                "mae_improvement_pct": improvement_over_baseline(
                    m["mae_return"], baseline["mae_return"]
                ),
                "rmse_improvement_pct": improvement_over_baseline(
                    m["rmse_return"], baseline["rmse_return"]
                ),
                "val_mae_return": r["val_mae_return"],
                "train_time_s": r["train_time_s"],
            }
        )
    pd.DataFrame(rows).to_csv(METRICS_FILE, index=False, float_format="%.4f")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dl", action="store_true", help="Deep Learning models only")
    parser.add_argument("--all", action="store_true", help="All models")
    args = parser.parse_args()

    train, validation, test, features = load_splits()
    splits = (train, validation, test)
    print(
        f"Train {period(train)} | Validation {period(validation)} | Test {period(test)}"
    )

    results = [run_baseline(splits, features)]
    if args.all or not args.dl:
        results += run_machine_learning(splits, features)
    if args.all or args.dl:
        from src.models.deep_learning import run_deep_learning

        results += run_deep_learning(load_dataset(), splits, features)

    save_results(results, test)
    print(pd.read_csv(METRICS_FILE).to_string(index=False))


if __name__ == "__main__":
    main()

"""Evaluation metrics shared by all models.

Models predict the five-day % return. The predicted exchange rate is rebuilt
as ``close * (1 + predicted_return / 100)``, so every model is evaluated on
both the variation and the price, on exactly the same test days.
"""

import numpy as np
import pandas as pd


def predicted_price(close: pd.Series, predicted_return_pct: np.ndarray) -> np.ndarray:
    """Exchange rate in five days implied by a predicted % return."""
    return np.asarray(close) * (1 + np.asarray(predicted_return_pct) / 100)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of days where the predicted direction matches the actual one.

    Days with no actual move, or with a predicted move of exactly zero, are
    left out. A model that never predicts a direction (the random walk)
    gets NaN.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = (y_true != 0) & (y_pred != 0)
    if not mask.any():
        return float("nan")
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])))


def evaluate(
    test: pd.DataFrame, predicted_return_pct: np.ndarray, target: str
) -> dict[str, float]:
    """All metrics for one model on one evaluation set.

    ``test`` must contain the current ``close``, the actual ``target_close``
    and the actual % return in column ``target``.
    """
    price_pred = predicted_price(test["close"], predicted_return_pct)
    return {
        "mae_return": mae(test[target], predicted_return_pct),
        "rmse_return": rmse(test[target], predicted_return_pct),
        "mae_price": mae(test["target_close"], price_pred),
        "rmse_price": rmse(test["target_close"], price_pred),
        "directional_accuracy": directional_accuracy(
            test[target], predicted_return_pct
        ),
    }


def improvement_over_baseline(model_error: float, baseline_error: float) -> float:
    """% reduction of an error metric versus the baseline (positive = better)."""
    return (baseline_error - model_error) / baseline_error * 100

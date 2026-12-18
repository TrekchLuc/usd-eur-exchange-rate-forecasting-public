import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    directional_accuracy,
    evaluate,
    improvement_over_baseline,
    mae,
    predicted_price,
    rmse,
)


def test_mae_and_rmse():
    y_true = np.array([1.0, -1.0, 2.0, 0.0])
    y_pred = np.array([0.0, 0.0, 0.0, 0.0])
    assert mae(y_true, y_pred) == pytest.approx(1.0)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(6 / 4))


def test_directional_accuracy_ignores_zero_moves():
    y_true = np.array([1.0, -1.0, 0.5, 0.0])
    y_pred = np.array([0.2, 0.3, 0.0, -0.4])
    # Only the first two days count: one right, one wrong
    assert directional_accuracy(y_true, y_pred) == pytest.approx(0.5)


def test_directional_accuracy_is_nan_without_predicted_direction():
    assert np.isnan(directional_accuracy(np.array([1.0, -1.0]), np.zeros(2)))


def test_predicted_price_from_return():
    close = pd.Series([0.90, 1.00])
    assert predicted_price(close, np.array([10.0, -5.0])) == pytest.approx([0.99, 0.95])


def test_evaluate_perfect_forecast_has_zero_error():
    test = pd.DataFrame(
        {
            "close": [0.90, 0.95],
            "target_close": [0.99, 0.95 * 0.98],
            "target": [10.0, -2.0],
        }
    )
    metrics = evaluate(test, test["target"].to_numpy(), target="target")
    assert metrics["mae_return"] == pytest.approx(0)
    assert metrics["rmse_price"] == pytest.approx(0)
    assert metrics["directional_accuracy"] == pytest.approx(1.0)


def test_improvement_over_baseline():
    assert improvement_over_baseline(0.9, 1.0) == pytest.approx(10.0)
    assert improvement_over_baseline(1.1, 1.0) == pytest.approx(-10.0)

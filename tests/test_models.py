import numpy as np
import pandas as pd

from src.models.baseline import RandomWalk
from src.models.machine_learning import build_models, tune_on_validation


def test_random_walk_predicts_no_change():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    predictions = RandomWalk().fit(X, pd.Series([0.1, 0.2, 0.3])).predict(X)
    assert predictions.shape == (3,)
    assert np.all(predictions == 0)


def test_machine_learning_models_return_one_prediction_per_row():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y = pd.Series(X["a"] * 0.5 + rng.normal(0, 0.1, 60))
    for name, model in build_models().items():
        predictions = model.fit(X, y).predict(X)
        assert predictions.shape == (60,), name
        assert np.isfinite(predictions).all(), name


def test_tuning_selects_lowest_validation_error():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["signal", "noise"])
    y = pd.Series(2 * X["signal"])
    model = build_models()["Elastic Net"]
    grid = {"model__alpha": [10.0, 0.001], "model__l1_ratio": [0.5]}
    params, score = tune_on_validation(model, grid, X[:150], y[:150], X[150:], y[150:])
    # A tiny penalty fits the exact linear relation, a huge one predicts zero
    assert params["model__alpha"] == 0.001
    assert score < 0.05

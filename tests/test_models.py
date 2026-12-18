import numpy as np
import pandas as pd
import pytest
import torch

from src.models.baseline import RandomWalk
from src.models.deep_learning import RecurrentRegressor, make_sequences
from src.models.machine_learning import build_models, tune_on_validation
from src.predict import make_prediction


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


def test_sequences_end_at_prediction_date():
    features = np.arange(20, dtype=float).reshape(10, 2)  # row i = [2i, 2i+1]
    sequences = make_sequences(features, np.array([3, 9]), length=4)
    assert sequences.shape == (2, 4, 2)
    # The window for position 3 covers rows 0-3 and nothing after
    np.testing.assert_array_equal(sequences[0], features[0:4])
    np.testing.assert_array_equal(sequences[1], features[6:10])


def test_sequences_require_full_history():
    with pytest.raises(ValueError):
        make_sequences(np.zeros((10, 2)), np.array([2]), length=4)


@pytest.mark.parametrize("cell", ["RNN", "LSTM", "GRU"])
def test_recurrent_model_outputs_one_value_per_sequence(cell):
    model = RecurrentRegressor(cell, n_features=3, hidden_size=8, num_layers=1)
    output = model(torch.zeros(5, 20, 3))
    assert output.shape == (5,)


def test_prediction_output_is_consistent():
    prediction = make_prediction("Random Walk")
    assert prediction["predicted_change_pct"] == 0
    assert prediction["predicted_rate"] == prediction["latest_rate"]
    for level in ("80%", "95%"):
        bounds = prediction["historical_range_full_history"][level]
        assert bounds["lower_rate"] < prediction["latest_rate"] < bounds["upper_rate"]

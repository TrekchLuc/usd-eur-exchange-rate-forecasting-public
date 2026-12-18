import numpy as np
import pandas as pd

from src.models.baseline import RandomWalk


def test_random_walk_predicts_no_change():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    predictions = RandomWalk().fit(X, pd.Series([0.1, 0.2, 0.3])).predict(X)
    assert predictions.shape == (3,)
    assert np.all(predictions == 0)

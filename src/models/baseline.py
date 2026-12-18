"""Naive random walk baseline.

The best guess for the rate in five days is today's rate, so the predicted
five-day return is always 0%. Every other model is compared against it.
"""

import numpy as np
import pandas as pd


class RandomWalk:
    """Random walk forecast with the same ``fit``/``predict`` interface as
    scikit-learn models, so it runs through the same training loop."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomWalk":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))

    def get_params(self) -> dict:
        return {}

"""Traditional Machine Learning models for the five-day return.

- Linear Regression: weighted sum of the features, fitted by least squares.
- Elastic Net: linear regression with L1 + L2 penalties, which shrink noisy
  coefficients towards zero (L1 can remove features entirely).
- Random Forest: average of many decision trees, each grown on a bootstrap
  sample; captures non-linear effects and interactions.
- XGBoost: trees added one after another, each correcting the errors of the
  previous ones (gradient boosting).

Every model is a scikit-learn ``Pipeline``. Linear models standardize the
features first; the scaler is fitted on the training data only, as part of the
pipeline.
"""

from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import config
from src.evaluation import mae


def build_models(seed: int = config.RANDOM_SEED) -> dict[str, Pipeline]:
    """Untrained models with default hyperparameters."""
    return {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Elastic Net": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", ElasticNet(max_iter=10_000, random_state=seed)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=config.RANDOM_FOREST_TREES,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
        "XGBoost": Pipeline(
            [
                (
                    "model",
                    XGBRegressor(
                        n_estimators=config.XGBOOST_TREES,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
    }


def tune_on_validation(
    model: Pipeline,
    grid: dict[str, list],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[dict, float]:
    """Pick the grid combination with the lowest validation MAE.

    A single chronological validation period is used instead of k-fold
    cross-validation, so training data always precedes validation data.
    Returns the best parameters and their validation MAE.
    """
    best_params, best_score = {}, float("inf")
    for values in product(*grid.values()) if grid else [()]:
        params = dict(zip(grid, values, strict=True))
        model.set_params(**params).fit(X_train, y_train)
        score = mae(y_val, model.predict(X_val))
        if score < best_score:
            best_params, best_score = params, score
    return best_params, best_score

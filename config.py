"""Central configuration: paths, forecasting setup and reproducibility settings."""

from pathlib import Path

# --- Paths (relative to the repository root) ---------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PREPROCESSED_DIR = DATA_DIR / "preprocessed"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

RAW_FILE = RAW_DIR / "USDEURSPOT_2025-08-16.csv"
PREPROCESSED_FILE = PREPROCESSED_DIR / "usdeur_daily.csv"
PROCESSED_FILE = PROCESSED_DIR / "usdeur_features.csv"

# --- Forecasting setup ---------------------------------------------------------
PRICE_COLUMN = "close"  # Price used for modelling (EUR per 1 USD)
HORIZON = 5  # Forecast horizon in trading days
LOOKBACK_WINDOWS = [5, 10, 20, 30]  # Trading-day windows for rolling features

# Historical range of five-day variations (original statistical approach):
# empirical quantiles of past moves, e.g. 0.025-0.975 for a 95% range.
RANGE_LEVELS = {"80%": (0.10, 0.90), "95%": (0.025, 0.975)}

# --- Chronological split ------------------------------------------------------
# Train: start -> TRAIN_END, validation: -> VALIDATION_END, test: the rest.
# Training and validation samples whose five-day target would reach into the
# next period are removed to avoid leakage.
TRAIN_END = "2022-12-31"
VALIDATION_END = "2023-12-31"

# --- Reproducibility ------------------------------------------------------------
RANDOM_SEED = 42

# --- Machine Learning hyperparameters -------------------------------------------
# Small grids, selected on the validation period only (lowest validation MAE).
# Models without a grid are trained once with these defaults.
ML_PARAM_GRIDS = {
    "Linear Regression": {},
    "Elastic Net": {
        "model__alpha": [0.01, 0.1, 1.0],
        "model__l1_ratio": [0.2, 0.5, 0.8],
    },
    "Random Forest": {
        "model__max_depth": [3, 5, 8],
        "model__min_samples_leaf": [20, 50],
    },
    "XGBoost": {
        "model__max_depth": [2, 3],
        "model__learning_rate": [0.03, 0.1],
    },
}
RANDOM_FOREST_TREES = 300
XGBOOST_TREES = 200

# --- Deep Learning hyperparameters ----------------------------------------------
# Small recurrent networks; the number of epochs is set by early stopping on the
# validation loss (best weights restored). The dropout rate is selected per
# network on the validation period (lowest validation MAE).
DL_PARAMS = {
    "sequence_length": 20,  # trading days of features fed to the network
    "hidden_size": 32,
    "num_layers": 1,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 64,
    "max_epochs": 200,
    "patience": 15,
}
DL_DROPOUT_GRID = [0.0, 0.1, 0.3, 0.5]  # dropout before the linear output layer

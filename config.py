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

"""Build model-ready features, the five-day target and chronological splits.

Preprocessed -> processed:
- Every feature at date t uses closes up to and including t only.
- The target is the % change of the close from t to t + HORIZON trading days.
- Price levels are not used directly (the series drifts over the decade); they
  enter through relative features such as the distance to a moving average.
"""

from pathlib import Path

import pandas as pd

import config
from src.preprocessing import forward_variation_pct

TARGET = "target_return_pct"


def build_features(
    close: pd.Series, windows: list[int] = config.LOOKBACK_WINDOWS
) -> pd.DataFrame:
    """Compute backward-looking features from the close price.

    - ``return_lag_k``: daily % return k days ago (k = 0 is today's return)
    - ``momentum_w``: % change over the last w days
    - ``volatility_w``: std of daily % returns over the last w days
    - ``dist_ma_w``: % distance between the close and its w-day moving average
    - ``dist_max_20`` / ``dist_min_20``: % distance to the 20-day high / low close
    """
    daily_return = close.pct_change() * 100
    features = {f"return_lag_{k}": daily_return.shift(k) for k in range(5)}
    for w in windows:
        features[f"momentum_{w}"] = (close / close.shift(w) - 1) * 100
        features[f"volatility_{w}"] = daily_return.rolling(w).std()
        features[f"dist_ma_{w}"] = (close / close.rolling(w).mean() - 1) * 100
    features["dist_max_20"] = (close / close.rolling(20).max() - 1) * 100
    features["dist_min_20"] = (close / close.rolling(20).min() - 1) * 100
    return pd.DataFrame(features, index=close.index)


def build_dataset(df: pd.DataFrame, horizon: int = config.HORIZON) -> pd.DataFrame:
    """Features, current close, target and target date for every usable day.

    Rows at the start without a full lookback window are dropped. The last
    ``horizon`` rows are kept with a missing target: they are the inputs of
    the live prediction.
    """
    close = df[config.PRICE_COLUMN]
    dataset = build_features(close)
    dataset["close"] = close
    dataset["target_date"] = pd.Series(close.index, index=close.index).shift(-horizon)
    dataset["target_close"] = close.shift(-horizon)
    dataset[TARGET] = forward_variation_pct(close, horizon)
    feature_columns = feature_names(dataset)
    return dataset.dropna(subset=feature_columns)


def feature_names(dataset: pd.DataFrame) -> list[str]:
    """Names of the model input columns."""
    excluded = {"close", "target_date", "target_close", TARGET}
    return [c for c in dataset.columns if c not in excluded]


def chronological_split(
    dataset: pd.DataFrame,
    train_end: str = config.TRAIN_END,
    validation_end: str = config.VALIDATION_END,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train, validation and test sets without shuffling.

    A sample belongs to a period only if both its date and its target date
    fall inside that period, so no training target uses validation or test
    prices. Rows without a target are excluded.
    """
    data = dataset.dropna(subset=[TARGET])
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    date, target_date = data.index, data["target_date"]

    train = data[target_date <= train_end]
    validation = data[(date > train_end) & (target_date <= validation_end)]
    test = data[date > validation_end]
    return train, validation, test


def run(
    input_path: Path = config.PREPROCESSED_FILE,
    output_path: Path = config.PROCESSED_FILE,
) -> pd.DataFrame:
    """Build the processed dataset from the preprocessed series and save it."""
    df = pd.read_csv(input_path, index_col="date", parse_dates=["date"])
    dataset = build_dataset(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, float_format="%.6f")
    return dataset


if __name__ == "__main__":
    data = run()
    train, validation, test = chronological_split(data)
    print(f"{len(feature_names(data))} features, {len(data)} rows")
    for name, part in [("train", train), ("validation", validation), ("test", test)]:
        print(
            f"{name:<10} {len(part):>5} rows  "
            f"{part.index.min():%Y-%m-%d} to {part.index.max():%Y-%m-%d}"
        )

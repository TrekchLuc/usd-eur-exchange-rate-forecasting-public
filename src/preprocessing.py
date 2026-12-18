"""Load the raw USD/EUR export and turn it into a clean daily price series.

Raw -> preprocessed:
1. Parse dates (``DD/MM/YYYY``) and rename the French columns to English.
2. Drop columns without information (volume is always 0, currency is constant,
   trailing empty column).
3. Sort chronologically, remove duplicate dates and rows with missing prices.
"""

from pathlib import Path

import pandas as pd

import config

COLUMN_NAMES = {
    "date": "date",
    "ouv": "open",
    "haut": "high",
    "bas": "low",
    "clot": "close",
}
PRICE_COLUMNS = ["open", "high", "low", "close"]


def load_raw(path: Path = config.RAW_FILE) -> pd.DataFrame:
    """Read the raw semicolon-separated export without modifying it."""
    return pd.read_csv(path, sep=";")


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize names and types, and return a sorted, date-indexed series."""
    df = raw[list(COLUMN_NAMES)].rename(columns=COLUMN_NAMES)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df[PRICE_COLUMNS] = df[PRICE_COLUMNS].apply(pd.to_numeric, errors="coerce")

    df = (
        df.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates(subset="date", keep="last")
        .set_index("date")
    )
    if (df["close"] <= 0).any():
        raise ValueError("Exchange rates must be strictly positive.")
    return df


def add_daily_variations(df: pd.DataFrame, column: str = "close") -> pd.DataFrame:
    """Add the daily absolute change and the daily percentage return."""
    df = df.copy()
    df["daily_change"] = df[column].diff()
    df["daily_return_pct"] = df[column].pct_change() * 100
    return df


def forward_variation_pct(prices: pd.Series, horizon: int) -> pd.Series:
    """Percentage change from day t to day t + horizon (in trading days).

    This is the quantity studied in the original notebook. The last
    ``horizon`` values are NaN because their future price is unknown.
    """
    return (prices.shift(-horizon) / prices - 1) * 100


def run(
    raw_path: Path = config.RAW_FILE, output_path: Path = config.PREPROCESSED_FILE
) -> pd.DataFrame:
    """Build the preprocessed dataset and save it as CSV."""
    df = add_daily_variations(clean(load_raw(raw_path)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, float_format="%.6f")
    return df


if __name__ == "__main__":
    data = run()
    print(
        f"Saved {len(data)} rows "
        f"({data.index.min():%Y-%m-%d} to {data.index.max():%Y-%m-%d}) "
        f"to {config.PREPROCESSED_FILE.relative_to(config.ROOT_DIR)}"
    )

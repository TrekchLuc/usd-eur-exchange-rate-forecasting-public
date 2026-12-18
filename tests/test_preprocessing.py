import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    add_daily_variations,
    clean,
    forward_variation_pct,
    load_raw,
)
from tests.markers import requires_raw_data


@pytest.fixture
def raw() -> pd.DataFrame:
    """Made-up rows in the original export format: unsorted, with a duplicate.

    The values are synthetic: the real quotes may not be redistributed.
    """
    return pd.DataFrame(
        {
            "date": [
                "07/01/2021 00:00",
                "05/01/2021 00:00",
                "06/01/2021 00:00",
                "06/01/2021 00:00",
            ],
            "ouv": [1.020, 1.000, 1.010, 1.010],
            "haut": [1.025, 1.005, 1.015, 1.015],
            "bas": [1.015, 0.995, 1.005, 1.005],
            "clot": [1.022, 1.008, 1.012, 1.012],
            "vol": [0, 0, 0, 0],
            "devise": ["EUR"] * 4,
            "Column1": [np.nan] * 4,
        }
    )


def test_clean_standardizes_columns_and_index(raw):
    df = clean(raw)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "date"
    assert df["close"].dtype == "float64"


def test_clean_sorts_and_removes_duplicates(raw):
    df = clean(raw)
    assert df.index.is_monotonic_increasing
    assert not df.index.duplicated().any()
    assert len(df) == 3


def test_clean_drops_rows_without_close(raw):
    raw.loc[0, "clot"] = None
    assert len(clean(raw)) == 2


def test_clean_rejects_non_positive_prices(raw):
    raw.loc[0, "clot"] = 0
    with pytest.raises(ValueError):
        clean(raw)


def test_daily_variations():
    df = pd.DataFrame({"close": [1.0, 1.1, 0.99]})
    out = add_daily_variations(df)
    assert np.isnan(out["daily_return_pct"].iloc[0])
    assert out["daily_change"].iloc[1] == pytest.approx(0.1)
    assert out["daily_return_pct"].iloc[2] == pytest.approx(-10.0)


def test_forward_variation_is_aligned_with_future_price():
    prices = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    variation = forward_variation_pct(prices, horizon=5)
    assert variation.iloc[0] == pytest.approx(500.0)  # 1.0 -> 6.0
    assert variation.iloc[1] == pytest.approx(250.0)  # 2.0 -> 7.0
    assert variation.iloc[2:].isna().all()  # future price unknown


@requires_raw_data
def test_raw_file_matches_documented_format():
    df = clean(load_raw())
    assert len(df) == 2559
    assert df.index.min() == pd.Timestamp("2015-08-17")
    assert df.index.max() == pd.Timestamp("2025-08-15")
    # Convention check: EUR per 1 USD stays within a plausible range
    assert df["close"].between(0.7, 1.2).all()

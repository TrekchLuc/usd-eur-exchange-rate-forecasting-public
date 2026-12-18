import numpy as np
import pandas as pd
import pytest

from src.features import (
    TARGET,
    build_dataset,
    build_features,
    chronological_split,
    feature_names,
)


@pytest.fixture
def prices() -> pd.DataFrame:
    """Random-walk prices on business days, long enough to cover three periods."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", "2023-12-29")
    close = 0.9 * np.exp(np.cumsum(rng.normal(0, 0.005, len(dates))))
    return pd.DataFrame({"close": close}, index=dates)


def test_features_use_only_past_data(prices):
    """Changing future prices must not change features computed today."""
    cutoff = prices.index[300]
    original = build_features(prices["close"]).loc[:cutoff]

    shocked = prices["close"].copy()
    shocked.loc[shocked.index > cutoff] *= 1.5
    recomputed = build_features(shocked).loc[:cutoff]

    pd.testing.assert_frame_equal(original, recomputed)


def test_target_is_five_day_forward_return(prices):
    dataset = build_dataset(prices, horizon=5)
    close = prices["close"]
    t = dataset.index[10]
    t_plus_5 = close.index[close.index.get_loc(t) + 5]

    assert dataset.loc[t, "target_date"] == t_plus_5
    assert dataset.loc[t, "target_close"] == pytest.approx(close.loc[t_plus_5])
    expected = (close.loc[t_plus_5] / close.loc[t] - 1) * 100
    assert dataset.loc[t, TARGET] == pytest.approx(expected)


def test_dataset_has_no_missing_features_and_keeps_live_rows(prices):
    dataset = build_dataset(prices, horizon=5)
    assert not dataset[feature_names(dataset)].isna().any().any()
    # The last five days have no known target but are kept for prediction
    assert dataset[TARGET].tail(5).isna().all()
    assert dataset.index[-1] == prices.index[-1]


def test_target_columns_are_not_features(prices):
    names = feature_names(build_dataset(prices))
    assert not {"close", "target_date", "target_close", TARGET} & set(names)


def test_chronological_split_has_no_overlap_or_leakage(prices):
    dataset = build_dataset(prices, horizon=5)
    train, validation, test = chronological_split(
        dataset, train_end="2021-12-31", validation_end="2022-12-31"
    )

    # Periods follow each other in time
    assert train.index.max() < validation.index.min()
    assert validation.index.max() < test.index.min()
    # No target reaches into the next period
    assert train["target_date"].max() <= pd.Timestamp("2021-12-31")
    assert validation["target_date"].max() <= pd.Timestamp("2022-12-31")
    # Rows without a target are excluded from every split
    assert not test[TARGET].isna().any()

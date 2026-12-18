import pandas as pd
import pytest

from src.analysis import historical_range, intra_window_extremes, variation_summary


def test_historical_range_uses_empirical_quantiles():
    # Prices doubling every step: every 1-step variation is exactly +100%
    prices = pd.Series([2.0**i for i in range(30)])
    out = historical_range(prices, horizon=1, levels={"95%": (0.025, 0.975)})
    assert out.loc["95%", "lower_pct"] == pytest.approx(100.0)
    assert out.loc["95%", "upper_pct"] == pytest.approx(100.0)


def test_variation_summary_counts_and_share_up():
    variations = pd.DataFrame({"var_5d": [-1.0, 0.0, 1.0, 2.0, None]})
    summary = variation_summary(variations)
    assert summary.loc["var_5d", "count"] == 4
    assert summary.loc["var_5d", "share_up"] == pytest.approx(0.5)


def test_intra_window_extremes_only_looks_forward():
    df = pd.DataFrame(
        {
            "high": [9.0, 1.1, 1.3, 1.2],
            "low": [0.1, 0.9, 0.95, 0.8],
            "close": [1.0, 1.0, 1.0, 1.0],
        }
    )
    out = intra_window_extremes(df, horizon=2)
    # Day 0 ignores its own high/low (9.0, 0.1) and uses days 1-2
    assert out.loc[0, "max_rise_pct"] == pytest.approx(30.0)
    assert out.loc[0, "max_fall_pct"] == pytest.approx(-10.0)
    # The last two days have an incomplete future window and are dropped
    assert list(out.index) == [0, 1]

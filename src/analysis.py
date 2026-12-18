"""Descriptive statistics of multi-day variations (original statistical approach)."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

import config
from src.preprocessing import forward_variation_pct


def variation_summary(variations: pd.DataFrame) -> pd.DataFrame:
    """Summary statistics for each column of percentage variations.

    Reproduces the summary table of the original notebook: central tendency,
    dispersion, shape, share of upward moves and empirical quantiles.
    """
    rows = {}
    for column in variations:
        a = variations[column].dropna().to_numpy(dtype=float)
        rows[column] = {
            "count": a.size,
            "mean": a.mean(),
            "median": np.median(a),
            "std": a.std(ddof=1),
            "min": a.min(),
            "max": a.max(),
            "skew": skew(a, bias=False),
            "excess_kurtosis": kurtosis(a, fisher=True, bias=False),
            "share_up": np.mean(a > 0),
            "q_05": np.percentile(a, 5),
            "q_25": np.percentile(a, 25),
            "q_75": np.percentile(a, 75),
            "q_95": np.percentile(a, 95),
        }
    return pd.DataFrame(rows).T


def historical_range(
    prices: pd.Series,
    horizon: int = config.HORIZON,
    levels: dict[str, tuple[float, float]] = config.RANGE_LEVELS,
) -> pd.DataFrame:
    """Empirical range of past ``horizon``-day percentage variations.

    For each level, returns the lower and upper empirical quantiles of all
    observed ``horizon``-day moves. This describes how much the rate has moved
    in the past; it is not a guaranteed prediction interval.
    """
    variations = forward_variation_pct(prices, horizon).dropna()
    return pd.DataFrame(
        {
            name: {
                "lower_pct": variations.quantile(lo),
                "upper_pct": variations.quantile(hi),
            }
            for name, (lo, hi) in levels.items()
        }
    ).T


def intra_window_extremes(
    df: pd.DataFrame, horizon: int = config.HORIZON
) -> pd.DataFrame:
    """Largest rise and fall reached during the next ``horizon`` trading days.

    Measured in % from today's close to the highest high and the lowest low of
    days t+1 to t+horizon.
    """
    future_high = pd.concat(
        [df["high"].shift(-k) for k in range(1, horizon + 1)], axis=1
    )
    future_low = pd.concat([df["low"].shift(-k) for k in range(1, horizon + 1)], axis=1)
    complete = future_high.notna().all(axis=1)
    out = pd.DataFrame(
        {
            "max_rise_pct": (future_high.max(axis=1) / df["close"] - 1) * 100,
            "max_fall_pct": (future_low.min(axis=1) / df["close"] - 1) * 100,
        }
    )
    return out[complete]

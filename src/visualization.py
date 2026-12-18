"""Shared plotting helpers to keep figures consistent across notebooks."""

import matplotlib.pyplot as plt
import pandas as pd

import config

PALETTE = {
    "actual": "#1f2937",
    "baseline": "#9ca3af",
    "primary": "#2563eb",
    "accent": "#ea580c",
    "positive": "#16a34a",
    "negative": "#dc2626",
}


def set_style() -> None:
    """Apply a clean, readable default style to all matplotlib figures."""
    plt.rcParams.update(
        {
            "figure.figsize": (11, 4.5),
            "figure.dpi": 100,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "savefig.bbox": "tight",
            "savefig.dpi": 120,
        }
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG in ``reports/figures``."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png")


def plot_predictions(
    predictions: pd.DataFrame, models: list[str], target: str
) -> plt.Figure:
    """Actual vs predicted five-day return (top) and exchange rate (bottom).

    ``predictions`` holds ``close``, ``target_close``, the actual return in
    ``target`` and one column of predicted returns per model.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    colors = plt.cm.tab10.colors
    axes[0].plot(
        predictions.index,
        predictions[target],
        color=PALETTE["actual"],
        lw=0.8,
        label="Actual",
    )
    axes[1].plot(
        predictions.index,
        predictions["target_close"],
        color=PALETTE["actual"],
        lw=1,
        label="Actual",
    )
    for i, name in enumerate(models):
        color = PALETTE["baseline"] if name == "Random Walk" else colors[i % 10]
        axes[0].plot(
            predictions.index, predictions[name], color=color, lw=1, label=name
        )
        price = predictions["close"] * (1 + predictions[name] / 100)
        axes[1].plot(predictions.index, price, color=color, lw=0.8, label=name)
    axes[0].set(title="Five-day % variation: actual vs predicted", ylabel="%")
    axes[1].set(
        title="Exchange rate in five days: actual vs predicted", ylabel="EUR per 1 USD"
    )
    axes[0].legend(ncol=len(models) + 1, fontsize=8, loc="upper left")
    return fig


def plot_metric_comparison(metrics: pd.DataFrame, metric: str) -> plt.Figure:
    """Horizontal bar chart of one metric per model, baseline highlighted."""
    data = metrics.sort_values(metric, ascending=False)
    colors = [
        PALETTE["baseline"] if m == "Random Walk" else PALETTE["primary"]
        for m in data["model"]
    ]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(data) + 1.5))
    ax.barh(data["model"], data[metric], color=colors)
    baseline = data.loc[data["model"] == "Random Walk", metric]
    if not baseline.empty:
        ax.axvline(baseline.iloc[0], color=PALETTE["accent"], ls="--", lw=1)
    for y, value in enumerate(data[metric]):
        ax.text(value, y, f" {value:.4f}", va="center", fontsize=9)
    ax.set(title=f"Test {metric} by model (dashed: random walk)", xlabel=metric)
    ax.grid(axis="y", visible=False)
    return fig

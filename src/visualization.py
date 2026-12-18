"""Shared plotting helpers to keep figures consistent across notebooks."""

import matplotlib.pyplot as plt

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

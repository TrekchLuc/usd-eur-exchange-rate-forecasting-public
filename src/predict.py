"""Forecast the USD/EUR rate five trading days after the latest observation.

Usage (from the repository root, after ``python -m src.train``):
    python -m src.predict                       # model with the best validation MAE
    python -m src.predict --model "Random Forest"

The selected model is refitted on every day whose five-day target is known,
with the hyperparameters chosen on the validation period. Deep Learning models
are not offered here: they rely on the validation period for early stopping.

The output keeps two things apart:
- the model's point forecast of the rate in five trading days;
- the historical range of past five-day variations (original statistical
  approach), which describes past behaviour and is not a prediction interval.
"""

import argparse
import json

import matplotlib.pyplot as plt
import pandas as pd

import config
from src.analysis import historical_range
from src.features import TARGET, feature_names
from src.models.baseline import RandomWalk
from src.models.machine_learning import build_models
from src.preprocessing import clean, load_raw
from src.train import EXPERIMENTS_FILE, load_dataset
from src.visualization import PALETTE, save_figure, set_style

PREDICTION_FILE = config.RESULTS_DIR / "latest_prediction.json"
RECENT_DAYS = 252  # about one year of trading days


def load_records() -> dict[str, dict]:
    """Experiment records of the models that can be refitted here."""
    if not EXPERIMENTS_FILE.exists():
        raise FileNotFoundError("Run `python -m src.train` first.")
    records = json.loads(EXPERIMENTS_FILE.read_text())
    return {r["model"]: r for r in records if r["family"] != "Deep Learning"}


def best_model_name(records: dict[str, dict]) -> str:
    """Model with the lowest validation MAE, excluding the baseline itself."""
    candidates = {k: r for k, r in records.items() if r["family"] != "Baseline"}
    return min(candidates, key=lambda k: candidates[k]["val_mae_return"])


def fit_model(name: str, records: dict[str, dict], known: pd.DataFrame):
    """Refit a model with its selected hyperparameters on all known targets."""
    features = feature_names(known)
    if name == "Random Walk":
        model = RandomWalk()
    else:
        model = build_models()[name].set_params(**records[name]["hyperparameters"])
    return model.fit(known[features], known[TARGET])


def make_prediction(model_name: str | None = None) -> dict:
    dataset = load_dataset()
    records = load_records()
    name = model_name or best_model_name(records)
    if name not in records:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(records)}.")

    known = dataset.dropna(subset=[TARGET])
    latest = dataset.iloc[[-1]]
    model = fit_model(name, records, known)
    predicted_return = float(model.predict(latest[feature_names(dataset)])[0])

    close = float(latest["close"].iloc[0])
    predicted_rate = close * (1 + predicted_return / 100)
    # The historical range uses the complete price history, as in the original
    # analysis (the model dataset drops the first 30 days).
    prices = clean(load_raw())[config.PRICE_COLUMN]

    def range_dict(series: pd.Series) -> dict:
        table = historical_range(series)
        return {
            level: {
                "lower_pct": round(row.lower_pct, 3),
                "upper_pct": round(row.upper_pct, 3),
                "lower_rate": round(close * (1 + row.lower_pct / 100), 4),
                "upper_rate": round(close * (1 + row.upper_pct / 100), 4),
            }
            for level, row in table.iterrows()
        }

    return {
        "observation_date": f"{latest.index[0]:%Y-%m-%d}",
        "latest_rate": close,
        "horizon_trading_days": config.HORIZON,
        "model": name,
        "predicted_rate": round(predicted_rate, 4),
        # Adding 0.0 turns a rounded -0.0 into 0.0
        "predicted_change_abs": round(predicted_rate - close, 4) + 0.0,
        "predicted_change_pct": round(predicted_return, 3) + 0.0,
        "model_test_mae_pct": round(records[name]["test_metrics"]["mae_return"], 3),
        "historical_range_full_history": range_dict(prices),
        "historical_range_last_year": range_dict(prices.iloc[-RECENT_DAYS:]),
    }


def plot_prediction(prediction: dict, history: pd.Series) -> plt.Figure:
    """Recent rate, model forecast and historical ranges around today's rate."""
    today = pd.Timestamp(prediction["observation_date"])
    target_day = today + pd.offsets.BDay(prediction["horizon_trading_days"])
    recent = history.iloc[-60:]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(recent.index, recent, color=PALETTE["actual"], lw=1.2, label="USD/EUR")
    ranges = prediction["historical_range_full_history"]
    for level, alpha in [("95%", 0.15), ("80%", 0.3)]:
        ax.fill_between(
            [today, target_day],
            [prediction["latest_rate"], ranges[level]["lower_rate"]],
            [prediction["latest_rate"], ranges[level]["upper_rate"]],
            color=PALETTE["primary"],
            alpha=alpha,
            label=f"Historical {level} range of five-day moves",
        )
    ax.plot(
        [today, target_day],
        [prediction["latest_rate"], prediction["predicted_rate"]],
        color=PALETTE["accent"],
        marker="o",
        label=f"{prediction['model']} forecast",
    )
    ax.set(
        title=(
            f"USD/EUR forecast for {prediction['horizon_trading_days']} trading days "
            f"after {prediction['observation_date']}"
        ),
        ylabel="EUR per 1 USD",
    )
    ax.legend(loc="upper left", fontsize=9)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="Model name, e.g. 'Random Forest'")
    args = parser.parse_args()

    prediction = make_prediction(args.model)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_FILE.write_text(json.dumps(prediction, indent=2))

    set_style()
    history = clean(load_raw())[config.PRICE_COLUMN]
    save_figure(plot_prediction(prediction, history), "prediction")

    p = prediction
    full = p["historical_range_full_history"]
    recent = p["historical_range_last_year"]
    print(f"Observation date        {p['observation_date']}")
    print(f"Latest USD/EUR rate     {p['latest_rate']:.4f} EUR per USD")
    print(f"Model                   {p['model']}")
    print(
        f"Forecast in {p['horizon_trading_days']} days     {p['predicted_rate']:.4f}"
        f"  ({p['predicted_change_abs']:+.4f} EUR, {p['predicted_change_pct']:+.3f}%)"
    )
    print(f"Model test MAE          {p['model_test_mae_pct']:.3f} percentage points")
    print("Historical range of five-day moves (past behaviour, not a guarantee):")
    for level in full:
        print(
            f"  {level}  full history {full[level]['lower_pct']:+.2f}% to "
            f"{full[level]['upper_pct']:+.2f}%  "
            f"({full[level]['lower_rate']:.4f} to {full[level]['upper_rate']:.4f})"
            f" | last year {recent[level]['lower_pct']:+.2f}% to "
            f"{recent[level]['upper_pct']:+.2f}%"
        )


if __name__ == "__main__":
    main()

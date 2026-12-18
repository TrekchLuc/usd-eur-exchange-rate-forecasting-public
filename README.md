# USD/EUR Exchange Rate Forecasting

[![CI](https://github.com/TrekchLuc/usd-eur-exchange-rate-forecasting-public/actions/workflows/ci.yml/badge.svg)](https://github.com/TrekchLuc/usd-eur-exchange-rate-forecasting-public/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-RNN%20%7C%20LSTM-red)

> **About this repository.** This is the public version of a project developed
> in a private repository, where the full history of issues and pull requests
> is kept. The source data (Boursorama, USD/EUR SPOT) may be used for personal
> analysis, but may not be reproduced or redistributed, even in part, without
> permission. It is therefore not included here, and this repository was
> created from a cleaned history that never contained it. The commit history
> is the original one: pull request numbers in merge commits (#7 to #26) refer
> to the private repository. To download the data and reproduce the results,
> see [`data/README.md`](data/README.md#getting-the-data).

> **Can Machine Learning and Deep Learning models outperform a simple baseline
> when predicting the USD/EUR exchange rate five trading days ahead?**

This project extends a personal statistical analysis from August 2025, which
measured how much the USD/EUR rate can move over five trading days, into an
end-to-end forecasting study. It compares a naive random walk, four Machine
Learning models and two recurrent neural networks on the same chronological
test period.

**Answer: no.** Over 2024 to mid-2025, the random walk has the lowest error. The
best models come within 1% of it, but none beats it consistently, including in a
year-by-year walk-forward check from 2019 to 2025. What the data does describe
reliably is the **size** of typical moves: 80% of five-day moves stay within
about ±1.3%.

![Improvement of each model over the random walk](reports/figures/comparison_improvement.png)

## Contents

- [Objectives](#objectives)
- [Dataset](#dataset)
- [Exploratory analysis](#exploratory-analysis)
- [Features and target](#features-and-target)
- [Models](#models)
- [Training and evaluation](#training-and-evaluation)
- [Results](#results)
- [Latest prediction](#latest-prediction)
- [Repository structure](#repository-structure)
- [Installation and usage](#installation-and-usage)
- [Limitations and future work](#limitations-and-future-work)

## Objectives

1. Analyse the distribution of five-day USD/EUR variations and how it changes
   over time.
2. Keep the original statistical approach, the empirical range of past
   five-day moves, as a description of typical uncertainty.
3. Predict the rate, and its absolute and % variation, five trading days ahead.
4. Compare a random walk baseline, Machine Learning and Deep Learning models
   with a fair, leakage-free and reproducible evaluation.

## Dataset

A single file from the original project: daily USD/EUR quotes (open, high, low,
close) from **2015-08-17 to 2025-08-15**, 2,559 trading days, downloaded from
[Boursorama](https://www.boursorama.com/bourse/devises/taux-de-change-dollar-euro-USD-EUR/)
(USD/EUR SPOT) on 2025-08-16. No external data is used.

> **The raw data is not included in this repository.** Boursorama allows its
> quotes to be used for personal analysis, but not to be reproduced or
> redistributed, even in part, without permission. The file was removed from
> the repository and its history, and the saved results contain no prices. See
> [`data/README.md`](data/README.md#getting-the-data) to download it and
> reproduce the results.

- **Convention:** the price of **1 USD in EUR** (values from 0.80 to 1.04).
- **Quality:** no missing values or duplicate dates. Prices are rounded to 3
  decimals (one tick ≈ 0.1%), and 74 rows have inconsistent high/low values,
  so only the close is used for modelling.
- **Stages:** `data/raw/` (unchanged export, not versioned) → `data/preprocessed/`
  (cleaned series) → `data/processed/` (features and targets). The two derived
  stages are rebuilt by the pipeline. See [`data/README.md`](data/README.md).

## Exploratory analysis

[`notebooks/01_exploratory_analysis.ipynb`](notebooks/01_exploratory_analysis.ipynb)
first reproduces the original notebook (open price, 1- to 5-day variations,
summary statistics, empirical ranges) with identical results, then extends it.

| Five-day move (close) | Lower | Upper |
|---|---|---|
| 80% of past moves | −1.29% | +1.22% |
| 95% of past moves | −2.13% | +2.13% |

![Five-day variation distribution](reports/figures/eda_five_day_distribution.png)

- **Centred on zero:** the average five-day move is about 0, and 48.5% of moves
  are up. Daily returns show almost no autocorrelation (≈ −0.01).
- **Wider inside the window:** in a typical week, the rate goes about 0.7%
  above and 0.65% below the starting close at some point, more than the final
  five-day change suggests.
- **Volatility changes over time:** the yearly standard deviation of five-day
  moves ranges from ~0.7% (2019, 2021) to ~1.5% (2015, 2022). A single
  full-history range is too wide in calm years and too narrow in turbulent
  ones.

![Rolling one-year range of five-day variations](reports/figures/eda_rolling_quantiles.png)

This historical range describes **past behaviour**. It is not a guaranteed
prediction interval: volatility changes, and consecutive five-day windows
overlap.

## Features and target

**Target:** the five-day % return of the close, `close[t+5] / close[t] − 1`. The
predicted rate is rebuilt as `close[t] × (1 + predicted return)`, so every model
is evaluated on both the variation and the rate.

**19 features**, all computed from closes up to day *t* only
([`src/features.py`](src/features.py)):

| Group | Features | Purpose |
|---|---|---|
| Lagged returns | `return_lag_0` … `return_lag_4` | Dynamics of the last week |
| Momentum | `momentum_{5,10,20,30}` | Trend over the window |
| Volatility | `volatility_{5,10,20,30}` | Volatility clustering seen in the EDA |
| Moving averages | `dist_ma_{5,10,20,30}` | Distance to the average (mean reversion) |
| Range position | `dist_max_20`, `dist_min_20` | Position within the 20-day range |

Raw price levels are not used as inputs because the series drifts over the
decade. They enter through these relative features.

## Models

| Family | Model | Idea |
|---|---|---|
| Baseline | **Random walk** | The rate in five days equals today's rate |
| Machine Learning | **Linear Regression** | Least-squares weighted sum of the features |
| | **Elastic Net** | Linear model with L1 + L2 penalties that shrink noisy coefficients |
| | **Random Forest** | Average of decorrelated decision trees |
| | **XGBoost** | Gradient-boosted trees, each correcting the previous ones |
| Deep Learning (PyTorch) | **RNN / LSTM** | One recurrent layer (32 units) reading the last 20 days of features, then dropout and a linear head |

## Training and evaluation

- **Chronological split, no shuffling:** train 2015-09 → 2022-12 (1,854 days),
  validation 2023 (250 days), test 2024-01 → 2025-08 (410 days, identical for
  all models).
- **No leakage:** a sample belongs to a period only if its five-day target also
  falls inside it. Scalers are fitted on the training period only, and tests
  check that changing future prices does not change past features.
- **Selection on validation only:** small hyperparameter grids for the ML
  models; dropout rate (0, 0.1, 0.3 or 0.5) and early stopping (best weights
  restored) for the networks. The test period is used once.
- **Metrics:** MAE and RMSE on the return (percentage points) and on the rate
  (EUR), directional accuracy, and % improvement over the random walk.
- **Robustness:** a yearly walk-forward evaluation (2019–2025) retrains the ML
  models on all previous years.
- **Reproducible:** fixed seed (42), all parameters in [`config.py`](config.py),
  and results saved in [`experiments/results/`](experiments/README.md).

## Results

Test period: 2024-01-02 to 2025-08-08 (410 days).

| Model | MAE return (pp) | RMSE return (pp) | MAE rate (EUR) | Directional accuracy | MAE vs random walk | Training time (s) |
|---|---|---|---|---|---|---|
| **Random Walk** | **0.7471** | 1.0015 | **0.0068** | n/a | — | 0.00 |
| Elastic Net | 0.7489 | 1.0032 | 0.0069 | 48.3% | −0.2% | 0.00 |
| RNN | 0.7503 | **0.9957** | 0.0069 | 50.4% | −0.4% | 2.9 |
| LSTM | 0.7535 | 1.0056 | 0.0069 | 49.9% | −0.8% | 1.4 |
| Random Forest | 0.7585 | 1.0173 | 0.0069 | 50.7% | −1.5% | 0.48 |
| Linear Regression | 0.7672 | 1.0098 | 0.0070 | 47.3% | −2.7% | 0.00 |
| XGBoost | 0.7798 | 1.0381 | 0.0071 | 50.4% | −4.4% | 0.16 |

On this test period, "always down" would score 51.7% directional accuracy and
"always up" 48.3%.

![Actual vs predicted, Machine Learning models](reports/figures/ml_predictions.png)

![Training and validation loss of the recurrent networks](reports/figures/dl_loss_curves.png)

![Walk-forward MAE improvement by year](reports/figures/walk_forward_improvement.png)

### Main findings

1. **The random walk wins.** No model has a lower MAE on the test period. The
   RNN's 0.6% lower RMSE is not meaningful, given its worse MAE.
2. **Regularisation chose "no signal".** Elastic Net, the best model on
   validation, removed every feature and predicts a constant (the training
   mean). The other models' forecasts are small (std ≈ 0.1–0.2% vs 1% for
   actual moves) and almost uncorrelated with the actual returns.
3. **Deep Learning does not help.** RNN and LSTM land in the same narrow
   range as the ML models. Without dropout, validation loss is lowest within
   the first four epochs, then the networks overfit, with about 1,800
   overlapping training sequences for up to 6,800 parameters. Dropout, selected
   on validation, makes the RNN overfit more slowly (test MAE from −0.6% to
   −0.4% against the random walk) but has no effect on the LSTM.
4. **The conclusion holds over time.** In the 2019–2025 walk-forward check, every
   ML model is worse than the random walk on average (−0.3% to −6.6%), beating
   it in at most 2 of 7 years.
5. **The differences are tiny.** The gaps between the best models and the
   baseline (< 1%) are much smaller than the year-to-year changes in error (MAE
   from 0.59 to 1.11 pp).

This is consistent with the weak-form efficiency of a major currency pair:
past prices alone carry almost no exploitable information about the next five
days. The full analysis is in [`reports/model_comparison.md`](reports/model_comparison.md).

## Latest prediction

```text
$ python -m src.predict
Observation date        2025-08-15
Latest USD/EUR rate     0.8540 EUR per USD
Model                   Elastic Net
Forecast in 5 days     0.8540  (+0.0000 EUR, -0.003%)
Model test MAE          0.749 percentage points
Historical range of five-day moves (past behaviour, not a guarantee):
  80%  full history -1.29% to +1.22%  (0.8430 to 0.8645) | last year -1.44% to +1.23%
  95%  full history -2.13% to +2.13%  (0.8358 to 0.8722) | last year -2.93% to +1.78%
```

![Latest forecast with the historical range](reports/figures/prediction.png)

The point forecast and the historical range are kept separate on purpose. The
model gives the expected value, which in practice is "no change", and the range
shows how far the rate has moved over five days in the past. Any model can be
selected with `--model`, e.g. `python -m src.predict --model "Random Forest"`.

## Repository structure

```text
├── .github/workflows/ci.yml     # Ruff + pytest on every pull request
├── config.py                    # Paths, horizon, windows, split dates, seeds, hyperparameters
├── data/
│   ├── raw/                     # Original export (not versioned, see data/README.md)
│   ├── preprocessed/            # Cleaned daily series (generated)
│   └── processed/               # Features and targets (generated)
├── experiments/results/         # Metrics, experiment records, predictions
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_baseline_and_ml.ipynb
│   ├── 03_deep_learning.ipynb
│   └── 04_model_comparison.ipynb
├── reports/
│   ├── figures/                 # All figures used in the notebooks and README
│   └── model_comparison.md      # Written analysis of the results
├── src/
│   ├── preprocessing.py         # Raw → clean daily series
│   ├── analysis.py              # Variation statistics and historical range
│   ├── features.py              # Features, target, chronological split
│   ├── evaluation.py            # Metrics shared by all models
│   ├── visualization.py         # Plot style and shared charts
│   ├── train.py                 # Train, select and evaluate all models
│   ├── predict.py               # Forecast for the latest observation
│   └── models/
│       ├── baseline.py          # Random walk
│       ├── machine_learning.py  # Linear, Elastic Net, Random Forest, XGBoost
│       └── deep_learning.py     # RNN, LSTM (PyTorch)
└── tests/                       # 30 pytest tests
```

## Installation and usage

Requires Python 3.12.

```bash
git clone https://github.com/TrekchLuc/usd-eur-exchange-rate-forecasting-public.git
cd usd-eur-exchange-rate-forecasting-public
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Download the raw data and save it as `data/raw/USDEURSPOT_2025-08-16.csv`
(instructions in [`data/README.md`](data/README.md#getting-the-data)), then
reproduce the pipeline:

```bash
python -m src.preprocessing   # data/preprocessed/usdeur_daily.csv
python -m src.features        # data/processed/usdeur_features.csv
python -m src.train --all     # train and evaluate all models (~30 s on CPU)
python -m src.predict         # forecast for the latest observation
```

Run the checks and the notebooks:

```bash
ruff check . && ruff format --check .
pytest
jupyter lab notebooks/
```

## Limitations and future work

**Limitations**
- **One input series.** Only the past USD/EUR rate is used, a deliberate scope
  choice. Exchange rates mainly react to interest-rate differentials,
  macroeconomic releases and risk sentiment.
- **Small, noisy data.** About 2,500 daily points rounded to 3 decimals, with
  overlapping five-day targets.
- **Limited selection.** A single validation year and small grids, by design.
- **Point forecasts only.** The historical range is descriptive, not a
  calibrated prediction interval.

**Possible extensions**
- Add explanatory data: interest-rate differentials (ECB vs Fed), inflation
  surprises, other currency pairs, volatility indices.
- Forecast the **size** of the next move (volatility), which the data shows to
  be more predictable than its direction, e.g. a range based on recent
  volatility instead of the full history.
- Extend the walk-forward evaluation to the Deep Learning models and to
  hyperparameter selection.
- Quantile regression to produce calibrated prediction intervals.

# Model comparison

**Question:** can Machine Learning and Deep Learning models outperform a simple
baseline when predicting the USD/EUR exchange rate five trading days ahead?

**Short answer:** no. On the test period and in a yearly walk-forward check, no
model beats the random walk in a consistent or meaningful way.

All numbers come from `python -m src.train --all` (`experiments/results/`) and
`notebooks/04_model_comparison.ipynb`.

## Setup

| Item | Choice |
|---|---|
| Data | Daily USD/EUR close (EUR per 1 USD), 2015-08-17 to 2025-08-15 |
| Target | Five-day % return; predicted rate = `close × (1 + return / 100)` |
| Features | 19 backward-looking features: lagged returns, momentum, rolling volatility, distance to moving averages and to the 20-day high/low |
| Train | 2015-09-28 to 2022-12-21 (1,854 days) |
| Validation | 2023-01-02 to 2023-12-20 (250 days), used for hyperparameter selection and early stopping |
| Test | 2024-01-02 to 2025-08-08 (410 days), used once |
| Leakage control | Samples whose target date falls in the next period are removed; scalers are fitted on training data only |
| Seed | 42 (results reproduce exactly) |

## Results on the test period

| Model | Family | MAE return (pp) | RMSE return (pp) | MAE rate (EUR) | RMSE rate (EUR) | Directional accuracy | MAE vs baseline | RMSE vs baseline | Training time (s) |
|---|---|---|---|---|---|---|---|---|---|
| **Random Walk** | Baseline | **0.7471** | 1.0015 | **0.0068** | 0.0092 | n/a | — | — | 0.00 |
| Elastic Net | ML | 0.7489 | 1.0032 | 0.0069 | 0.0092 | 48.3% | −0.2% | −0.2% | 0.00 |
| GRU | DL | 0.7505 | 1.0038 | 0.0069 | 0.0092 | 50.1% | −0.4% | −0.2% | 3.7 |
| RNN | DL | 0.7517 | **0.9975** | 0.0069 | 0.0092 | 52.2% | −0.6% | +0.4% | 6.9 |
| LSTM | DL | 0.7527 | 1.0046 | 0.0069 | 0.0092 | 50.1% | −0.7% | −0.3% | 1.4 |
| Random Forest | ML | 0.7585 | 1.0173 | 0.0069 | 0.0093 | 50.7% | −1.5% | −1.6% | 0.44 |
| Linear Regression | ML | 0.7672 | 1.0098 | 0.0070 | 0.0093 | 47.3% | −2.7% | −0.8% | 0.00 |
| XGBoost | ML | 0.7798 | 1.0381 | 0.0071 | 0.0095 | 50.4% | −4.4% | −3.7% | 0.15 |

Training times are measured on a laptop CPU and vary slightly between runs.
For directional accuracy, the reference on this test period is 51.7% for
"always down" and 48.3% for "always up" (non-zero moves only).

![MAE and RMSE improvement over the random walk](figures/comparison_improvement.png)

## Walk-forward check (Machine Learning models)

Each year from 2019 to 2025 is predicted by models trained on all previous years,
with the hyperparameters selected on 2023.

| Model | Mean MAE improvement over the random walk | Years better than the random walk (of 7) |
|---|---|---|
| Elastic Net | −0.3% | 2 |
| Random Forest | −1.8% | 2 |
| Linear Regression | −2.8% | 1 |
| XGBoost | −6.6% | 0 |

![Walk-forward MAE improvement by year](figures/walk_forward_improvement.png)

## Analysis

**Which model performs best?** The random walk, with the lowest MAE on both the
five-day return and the rate. Elastic Net, GRU and RNN are the closest, within
1%. The RNN is the only model with a lower RMSE than the random walk, by 0.4%,
which is not meaningful given that its MAE is worse.

**Do Machine Learning models outperform the baseline?** No. Elastic Net, the
best-validated model, selected its strongest penalty and removed every
feature: it predicts a constant (+0.02%, the training mean). The other models
use the features, but their predictions are small (standard deviation 0.1–0.2%
against 1% for actual moves) and almost uncorrelated with the actual returns
(−0.05 to +0.05).

**Do Deep Learning models improve upon traditional models?** No. They land in
the same narrow range as the Machine Learning models. Their validation loss is
lowest within the first four epochs, while the training loss keeps falling: the
networks overfit the training period. With about 1,800 overlapping training
sequences (about 370 non-overlapping five-day periods) for 1,700 to 6,800
parameters, the dataset is small for Deep Learning.

**Are the improvements meaningful?** No. The differences between the best models
and the random walk are below 1%, much smaller than the variation of the error
from one year to the next (MAE between 0.59 and 1.11 percentage points
depending on the year). Directional accuracy stays within the 48–52% range of
trivial rules.

## Limitations

- **One input series.** Only the past USD/EUR rate is used, as the project is
  restricted to the original dataset. Exchange rates mainly react to interest
  rates, macroeconomic news and risk sentiment.
- **Small, noisy data.** About 2,500 daily observations, rounded to 3 decimals
  (one tick ≈ 0.1%), with overlapping five-day targets.
- **Limited selection.** One validation year and small grids, by design.
- **Point forecasts only.** The historical range of past five-day moves shows
  the order of magnitude of the uncertainty, but it is not a calibrated
  prediction interval, and volatility changes over time.

## Takeaway

The results are consistent with the weak-form efficiency of a major currency
pair: past prices alone carry almost no exploitable information about the
direction of the next five days. The data does describe the **size** of typical
moves well (80% of five-day moves within about ±1.3%), which is why the
prediction script reports the historical range next to the point forecast.

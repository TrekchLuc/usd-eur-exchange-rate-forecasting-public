# Experiments

Results are produced by the training script and stored as plain files, so every
number in the notebooks and the README can be traced and regenerated.

```bash
python -m src.train --all   # baseline + Machine Learning + Deep Learning
python -m src.predict       # latest forecast
```

## Files in `results/`

| File | Content |
|---|---|
| `metrics.csv` | One row per model: test MAE/RMSE on the five-day return (pp) and on the rate (EUR), directional accuracy, improvement over the random walk, validation MAE, training time (s) |
| `experiments.json` | Full record per model: hyperparameters, feature list, train/validation/test periods, random seed, validation and test metrics, training time; plus, for Deep Learning models, the validation MAE of each dropout rate tried, the best epoch and the loss history |
| `test_predictions.csv` | Actual five-day return and the predicted return of every model on the test period. Prices are not saved, as the source data may not be redistributed |
| `latest_prediction.json` | Output of `src.predict`: latest observation, model forecast and historical range of five-day moves |

## Reproducibility

- All parameters (paths, horizon, windows, split dates, grids, network sizes)
  are in `config.py`.
- The random seed (42) is fixed for scikit-learn, XGBoost, NumPy and PyTorch.
  Re-running `python -m src.train --all` gives identical metrics; only the
  training times change.
- Running the script again updates the entries of the models it trains and
  keeps the others.

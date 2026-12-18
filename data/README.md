# Data

The project uses a single dataset: daily USD/EUR spot quotes exported on
2025-08-16. No other data source is used.

## Source

- **Website:** [Boursorama](https://www.boursorama.com/), quote page
  [USD/EUR SPOT](https://www.boursorama.com/bourse/devises/taux-de-change-dollar-euro-USD-EUR/)
  (provider: SIX, "Forex 2").
- **How it was obtained:** with the historical quotes download of the quote
  page (daily data, about 10 years), on 2025-08-16. The file name follows the
  site's export pattern, `<instrument>_<download date>`, and the French column
  names (`ouv`, `haut`, `bas`, `clot`, `vol`, `devise`) are those of its export.
- **Terms of use:** the data is free to view and download for personal
  analysis, but Boursorama's [legal notice](https://www.boursorama.com/aide/mentions-legales-et-cgu)
  does not allow its databases to be reproduced or redistributed, even in part,
  without prior permission. Check these terms before sharing the raw file
  publicly.
- **Openly licensed alternative:** the European Central Bank publishes the
  daily USD/EUR reference rate
  ([EXR.D.USD.EUR.SP00.A](https://data.ecb.europa.eu/data/datasets/EXR/EXR.D.USD.EUR.SP00.A)),
  free to reuse with attribution. It has one value per day (no open, high or
  low) and is quoted as USD per EUR, so it would need inverting.

## Stages

| Folder | Content | Versioned |
|---|---|---|
| `raw/` | Original export, unchanged | Yes |
| `preprocessed/` | Cleaned and standardized daily series | No (rebuilt by the pipeline) |
| `processed/` | Model-ready features and targets | No (rebuilt by the pipeline) |

## Raw file: `raw/USDEURSPOT_2025-08-16.csv`

- 2,559 trading days, from 2015-08-17 to 2025-08-15 (Monday to Friday only).
- Semicolon-separated, with French column names:

| Column | Meaning | Notes |
|---|---|---|
| `date` | Trading day (`DD/MM/YYYY 00:00`) | No duplicates, sorted ascending |
| `ouv` | Open | |
| `haut` | High | |
| `bas` | Low | |
| `clot` | Close | Used for modelling |
| `vol` | Volume | Always 0, dropped |
| `devise` | Quote currency | Always `EUR`, dropped |
| `Column1` | Empty trailing column | Dropped |

**Convention:** values range from 0.80 to 1.04, so each value is the **price of
1 USD in EUR** (USD/EUR).

**Known limitations:**

- Prices are rounded to 3 decimals (a tick of about 0.1%), and about 11% of
  days show an unchanged close.
- 74 rows have a high below the open or close, or a low above them, most
  likely because of rounding in the source. Only the close is used as a model
  input, so these rows are kept.
- Some gaps of 2 to 5 calendar days in addition to weekends (holidays). All
  horizons are expressed in trading days (rows), not calendar days.

## Rebuilding the derived stages

```bash
python -m src.preprocessing   # raw -> preprocessed/usdeur_daily.csv
python -m src.features        # preprocessed -> processed/usdeur_features.csv
```

- **Preprocessed** (`src/preprocessing.py`): English column names, parsed dates,
  uninformative columns dropped, sorted by date, duplicates and missing prices
  removed, daily change and daily % return added. 2,559 rows.
- **Processed** (`src/features.py`): 19 backward-looking features computed from
  the close, the current close, and the five-day target (`target_return_pct`,
  `target_close`, `target_date`). The first 30 days are dropped (incomplete
  lookback window); the last 5 days are kept with an empty target and serve as
  inputs for the live prediction. 2,529 rows.

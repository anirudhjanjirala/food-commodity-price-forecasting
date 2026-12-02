# Food Commodity Price Forecasting & AutoML Experiment

Multi-horizon (`1-week` and `4-week`) reproducible commodity forecasting framework comparing statistical time-series baselines (**Naive Persistence**, **4-Week Moving Average**, **Holt-Winters Exponential Smoothing**) against an **Exogenous AutoML Pipeline** with expanding walk-forward evaluation and automated leakage tests (`pytest`).

## Project Objective
1. **Engineer leak-free exogenous features:** Combine weekly `Wheat`, `Corn`, and `Soybean` prices (`USD/MT`) with macro/freight/FX drivers (`WTI Crude Oil`, `DXY`, `USD/BRL`, `USD/INR`), cross-commodity spreads (`soy_corn_ratio`, `wheat_corn_spread`), `14-week RSI`, rolling volatility, and seasonality.
2. **Benchmark against strong baselines:** Compare Naive Persistence, MA(4), and expanding-window `statsmodels` **Holt-Winters ETS** against 7 AutoML model families tuned with `TimeSeriesSplit(n_splits=5)` plus **Expanding Walk-Forward Refits**.
3. **Evaluate on a strict 26-week holdout (`2026-06-12` to `2026-12-04`):** Measure **MAE**, **RMSE**, **MAPE (%)**, **MASE** (vs. Naive), **Directional Accuracy (%)**, and **Permutation Feature Importance**.
4. **Enforce reproducibility & zero leakage:** Log dataset SHA-256 hashes, hyperparameters, and metrics in `experiments/experiment_log.json`, backed by `pytest` leakage tests.

## Repository Structure
```text
food-commodity-price-forecasting/
├── data/
│   └── weekly_commodity_prices.csv     # Weekly Wheat, Corn, Soybeans + macro/FX drivers
├── scripts/
│   ├── 00_prepare_dataset.py           # Prepares weekly dataset & cross-commodity spreads
│   └── 01_run_forecasting_automl.py    # Baselines, ETS, TimeSeriesSplit AutoML & Walk-Forward
├── tests/
│   └── test_forecasting.py             # Zero-leakage & artifact integrity pytest suite
├── experiments/
│   ├── experiment_log.json             # Hashes, parameters, CV & holdout metrics
│   └── EXPERIMENT_NOTES.md             # Multi-horizon & CV-vs-Holdout analysis
└── reports/
    ├── model_comparison.csv            # Full comparison table (h=1 & h=4)
    ├── holdout_predictions.csv         # Actual vs Baseline vs ETS vs AutoML predictions
    ├── feature_importance.csv          # Holdout permutation importance scores
    ├── forecast_comparison_h1.png      # 1-Week Ahead holdout & MAE plots
    ├── forecast_comparison_h4.png      # 4-Week Ahead holdout & MAE plots
    └── feature_importance.png          # Top exogenous & technical drivers
```

![4-Week Forecast Comparison](reports/forecast_comparison_h4.png)
![Feature Importance](reports/feature_importance.png)

## Reproduce & Test
```bash
pip install -r requirements.txt
python scripts/00_prepare_dataset.py
python scripts/01_run_forecasting_automl.py
python -m pytest -v
```

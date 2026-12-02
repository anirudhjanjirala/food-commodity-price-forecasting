# Food Commodity Price Forecasting & AutoML Experiment

Reproducible time-series baseline and AutoML comparison for weekly **Soybean** and **Wheat** prices (`USD/MT`), evaluated strictly on a later 26-week chronological holdout period.

## Project Objective
1. Reproduce simple time-series baselines (**Naive Persistence** and **4-Week Moving Average**).
2. Run an automated model search and hyperparameter tuning pipeline (**AutoML** across Ridge, Lasso, Random Forest, Extra Trees, Gradient Boosting, and HistGradientBoosting) using `TimeSeriesSplit(n_splits=5)`.
3. Compare all models on a strictly later **26-week holdout window** (`2026-06-12` to `2026-12-04`) using **MAE**, **RMSE**, and **MAPE**.
4. Log dataset SHA-256 hashes, date ranges, hyperparameters, and error metrics for full teammate reproducibility.

## Repository Structure
```text
food-commodity-price-forecasting/
├── data/
│   └── weekly_commodity_prices.csv     # Weekly Soybeans & Wheat prices (USD/MT)
├── scripts/
│   ├── 00_prepare_dataset.py           # Prepares weekly dataset & logs SHA-256 hash
│   └── 01_run_forecasting_automl.py    # Runs baselines, TimeSeriesSplit AutoML & holdout eval
├── experiments/
│   ├── experiment_log.json             # Machine-readable settings, hashes & metrics
│   └── EXPERIMENT_NOTES.md             # Key findings & baseline vs AutoML analysis
└── reports/
    ├── model_comparison.csv            # Full holdout metrics table
    ├── holdout_predictions.csv         # Actual vs Baseline vs AutoML weekly forecasts
    └── forecast_comparison.png         # Holdout plots & MAE comparison charts
```

## Key Results Summary
- **Soybeans Holdout:** `Baseline_Naive_Persistence` achieved the lowest error (**MAE $8.72/MT**, **RMSE $10.75/MT**, **MAPE 1.95%**), beating CV-selected `AutoML_Ridge` (**MAE $11.13/MT**).
- **Wheat Holdout:** CV-selected `AutoML_Lasso` achieved the lowest error (**MAE $6.89/MT**, **RMSE $8.18/MT**, **MAPE 2.87%**), narrowly outperforming `Baseline_Naive_Persistence` (**MAE $6.94/MT**) and outperforming all tree-based ensembles (**MAE $8.57–$9.77/MT**).

![Forecast Comparison](reports/forecast_comparison.png)

## How to Reproduce
```bash
pip install -r requirements.txt
python scripts/00_prepare_dataset.py
python scripts/01_run_forecasting_automl.py
```

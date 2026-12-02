# Experiment Notes: Commodity Price Forecasting & AutoML

## 1. Experiment Setup (Reproducibility)
- **Dataset:** `data/weekly_commodity_prices.csv` (SHA-256: `148bfaf5d74f42e7e674a5cdf5804d9be9916c3adba92afc1e32c0ab878717ed`)
- **Target:** 1-week-ahead price (`USD/MT`) for **Soybeans** and **Wheat**
- **Training Window:** `2022-04-08` to `2026-06-05` (`218` weekly observations per commodity)
- **Holdout Period:** `2026-06-12` to `2026-12-04` (`26` later weeks — strictly unseen during training/tuning)
- **Cross-Validation:** `TimeSeriesSplit(n_splits=5)` (expanding chronological folds, no random shuffling)
- **Random Seed:** `42`

## 2. Results Comparison (Holdout Period)

### Soybeans
| Model | CV MAE | Holdout MAE (USD/MT) | Holdout RMSE (USD/MT) | Holdout MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| **Baseline_Naive_Persistence** | — | **8.72** | **10.75** | **1.95%** |
| AutoML_Lasso (`alpha=1.0`) | 15.53 | 9.07 | 11.02 | 2.02% |
| AutoML_RandomForest | 28.65 | 10.82 | 13.29 | 2.39% |
| AutoML_Ridge (`alpha=10.0`, CV winner) | 12.33 | 11.13 | 14.19 | 2.47% |
| AutoML_GradientBoosting | 29.65 | 11.62 | 13.96 | 2.56% |
| AutoML_HistGradientBoosting | 34.00 | 12.24 | 15.04 | 2.70% |
| Baseline_MA4 | — | 15.38 | 17.86 | 3.42% |
| AutoML_ExtraTrees | 32.44 | 15.93 | 20.37 | 3.49% |

### Wheat
| Model | CV MAE | Holdout MAE (USD/MT) | Holdout RMSE (USD/MT) | Holdout MAPE (%) |
| :--- | ---: | ---: | ---: | ---: |
| **AutoML_Lasso (`alpha=5.0`, CV winner)** | **9.22** | **6.89** | **8.18** | **2.87%** |
| Baseline_Naive_Persistence | — | 6.94 | 8.26 | 2.89% |
| AutoML_Ridge (`alpha=10.0`) | 14.87 | 7.96 | 10.86 | 3.29% |
| AutoML_GradientBoosting | 27.37 | 8.57 | 11.10 | 3.48% |
| AutoML_RandomForest | 23.01 | 8.59 | 11.23 | 3.50% |
| AutoML_ExtraTrees | 21.36 | 8.93 | 11.64 | 3.63% |
| AutoML_HistGradientBoosting | 25.40 | 9.77 | 13.23 | 3.93% |
| Baseline_MA4 | — | 11.84 | 14.24 | 4.97% |

## 3. Key Findings & Takeaways
1. **Simple Baselines Are Hard to Beat:** On Soybeans, the **Naive Persistence baseline** (`MAE = $8.72/MT`) outperformed every AutoML model on the holdout period. Liquid futures behave closely to a random walk week-to-week when using price-only lag features.
2. **Regularized Linear Models Beat Tree Ensembles:** On Wheat, `AutoML_Lasso` (`MAE = $6.89/MT`) marginally beat Naive Persistence (`$6.94/MT`) and significantly outperformed tree ensembles (`$8.57–$9.77/MT`), because L1 regularization shrank noisy lags while preserving the current price level, whereas tree ensembles struggle to extrapolate outside historical training regimes with small weekly sample sizes (`n=218`).
3. **Next Iteration Ideas:** Add exogenous fundamental drivers (USDA WASDE ending-stock revisions, export sales pace, freight indices, and USD/BRL or USD/INR FX) rather than relying solely on lagged prices.

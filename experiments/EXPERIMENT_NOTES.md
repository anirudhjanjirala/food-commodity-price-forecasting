# Experiment Notes: Multi-Horizon Commodity Forecasting & AutoML

## 1. Experiment Setup (Reproducibility)
- **Dataset:** `data/weekly_commodity_prices.csv` (`771` weekly Friday observations across `Wheat`, `Corn`, `Soybeans` + exogenous `WTI Crude Oil`, `DXY`, `USD/BRL`, `USD/INR`, and cross-commodity spreads; SHA-256 logged in `experiment_log.json`).
- **Horizons Evaluated:** `1-Week Ahead (h=1)` (tactical weekly desk) and `4-Week Ahead (h=4)` (1-month sourcing budget).
- **Target Formulation:** Predict price change $\Delta y_{t+h} = y_{t+h} - y_t$ and reconstruct $\hat{y}_{t+h} = y_t + \widehat{\Delta y}_{t+h}$ so tree ensembles do not fail when prices trend outside historical ranges.
- **Holdout Period:** Strictly later **26-week chronological holdout** (`2026-06-12` to `2026-12-04`).
- **Baselines:** `Baseline_Naive_Persistence`, `Baseline_MA4`, and expanding-window `Baseline_HoltWinters_ETS` (`statsmodels` damped additive trend).
- **AutoML Search:** `TimeSeriesSplit(n_splits=5)` across `Ridge`, `Lasso`, `ElasticNet`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, and `HistGradientBoosting`, plus **Expanding Walk-Forward Refit** of the CV-winning model.

## 2. Holdout Results Summary

### 1-Week Ahead (`h=1`)
| Commodity | Naive MAE | ETS MAE | CV-Winner Walk-Forward | Walk-Fwd MAE | Best Holdout Model | Best MAE (MASE) | Best Dir Acc (%) |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| **Wheat** | 6.93 | 6.92 | `AutoML_Lasso_WalkForward` | **6.84** | `AutoML_RandomForest` | **6.46** (`0.932`) | `65.4%` (`Ridge`) |
| **Corn** | **4.52** | 4.53 | `AutoML_ExtraTrees_WalkForward` | 4.76 | `Baseline_Naive_Persistence` | **4.52** (`1.000`) | `57.7%` (`ExtraTrees_WF`) |
| **Soybeans** | **8.71** | 8.98 | `AutoML_ExtraTrees_WalkForward` | 8.95 | `Baseline_Naive_Persistence` | **8.71** (`1.000`) | `57.7%` (`HistGB`) |

### 4-Week Ahead (`h=4`)
| Commodity | Naive MAE | ETS MAE | CV-Winner Walk-Forward | Walk-Fwd MAE | Best Holdout Model | Best MAE (MASE) | Best Dir Acc (%) |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: | ---: |
| **Wheat** | 18.85 | 18.78 | `AutoML_ExtraTrees_WalkForward` | 19.51 | `AutoML_ElasticNet` | **17.72** (`0.940`) | `80.8%` (`Ridge`) |
| **Corn** | **13.78** | 13.86 | `AutoML_ExtraTrees_WalkForward` | 16.10 | `Baseline_Naive_Persistence` | **13.78** (`1.000`) | `50.0%` (`ETS`) |
| **Soybeans** | 23.12 | 22.94 | `AutoML_ElasticNet_WalkForward` | **22.82** | `AutoML_Lasso` | **22.13** (`0.957`) | `65.4%` (`MA4`) |

## 3. Top Permutation Drivers (4-Week Ahead Holdout)
- **Wheat (`AutoML_ExtraTrees`):** `crude_ret_4w` (WTI Crude freight/energy proxy, `+0.2150`), `rsi_14w` (`+0.1650`), `soy_corn_ratio` (`+0.0164`).
- **Corn (`AutoML_ExtraTrees`):** `rsi_14w` (`+0.2820`), `price_vs_ma12_pct` (`+0.1228`), `ret_12w` (`+0.0472`).
- **Soybeans (`AutoML_ElasticNet`):** `rsi_14w` (`+0.8127`), `ret_8w` (`+0.2125`), `ret_12w` (`+0.1336`).

## 4. Key Analytical Conclusions
1. **Horizon Matters:** At `1-week` ahead, liquid futures (`Corn`, `Soybeans`) behave close to a random walk, making Naive Persistence hard to beat; at `4-week` ahead, momentum/mean-reversion (`rsi_14w`, `ret_8w`) and energy/freight (`crude_ret_4w`) add measurable predictive signal (`MASE < 1.0`).
2. **CV Winner != Guaranteed Holdout Winner:** On 4-week Wheat, `AutoML_ExtraTrees` had the lowest `TimeSeriesSplit` CV error (`11.80`) but underperformed Naive (`19.51` vs `18.85`) on the later holdout, whereas simpler regularized linear models (`ElasticNet`, `Ridge`) generalized far better—highlighting why holdout validation and baseline benchmarking are critical.
3. **Zero-Leakage Verification:** Automated `pytest` checks confirm that perturbing future prices leaves earlier feature vectors untouched.

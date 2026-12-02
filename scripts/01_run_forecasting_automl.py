"""Multi-horizon (1-Week & 4-Week) Commodity Forecasting: Statistical Baselines vs Exogenous AutoML."""

import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

HOLDOUT_WEEKS = 26
HORIZONS = [1, 4]
RANDOM_STATE = 42

FEATURE_COLS = [
    "ret_1w", "ret_2w", "ret_4w", "ret_8w", "ret_12w",
    "roll_vol_4w", "roll_vol_12w", "price_vs_ma4_pct", "price_vs_ma12_pct", "rsi_14w",
    "crude_ret_1w", "crude_ret_4w", "dxy_ret_1w", "dxy_ret_4w",
    "usd_brl_ret_4w", "usd_inr_ret_4w",
    "soy_corn_ratio", "wheat_corn_spread",
    "sin_week", "cos_week",
]


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def make_features(comm_df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Build strictly leak-free lag, exogenous macro/FX, spread, and seasonality features."""
    df = comm_df.sort_values("date").copy()
    df["dt"] = pd.to_datetime(df["date"])

    # Price return lags (known at time t)
    for w in [1, 2, 4, 8, 12]:
        df[f"ret_{w}w"] = df["price_usd_mt"].pct_change(w) * 100.0

    weekly_ret = df["price_usd_mt"].pct_change() * 100.0
    df["roll_vol_4w"] = weekly_ret.rolling(4).std().fillna(0.0)
    df["roll_vol_12w"] = weekly_ret.rolling(12).std().fillna(0.0)

    ma4 = df["price_usd_mt"].rolling(4).mean()
    ma12 = df["price_usd_mt"].rolling(12).mean()
    df["price_vs_ma4_pct"] = ((df["price_usd_mt"] / ma4) - 1.0) * 100.0
    df["price_vs_ma12_pct"] = ((df["price_usd_mt"] / ma12) - 1.0) * 100.0
    df["rsi_14w"] = compute_rsi(df["price_usd_mt"], 14)

    # Exogenous drivers (strictly lagged / contemporaneous at time t)
    df["crude_ret_1w"] = df["crude_oil_usd_bbl"].pct_change(1) * 100.0
    df["crude_ret_4w"] = df["crude_oil_usd_bbl"].pct_change(4) * 100.0
    df["dxy_ret_1w"] = df["dxy_index"].pct_change(1) * 100.0
    df["dxy_ret_4w"] = df["dxy_index"].pct_change(4) * 100.0
    df["usd_brl_ret_4w"] = df["usd_brl"].pct_change(4) * 100.0
    df["usd_inr_ret_4w"] = df["usd_inr"].pct_change(4) * 100.0

    # Seasonality
    week_num = df["dt"].dt.isocalendar().week.astype(int)
    df["sin_week"] = np.sin(2 * np.pi * week_num / 52.0)
    df["cos_week"] = np.cos(2 * np.pi * week_num / 52.0)

    # Target: h-week-ahead price & delta (predicting price change fixes tree extrapolation)
    df["target_price"] = df["price_usd_mt"].shift(-horizon)
    df["target_delta"] = df["target_price"] - df["price_usd_mt"]
    df["target_date"] = df["date"].shift(-horizon)

    # Baselines aligned with target_price
    df["baseline_naive"] = df["price_usd_mt"]
    df["baseline_ma4"] = ma4

    return df.dropna().reset_index(drop=True)


def build_automl_candidates() -> list[tuple[str, object, dict]]:
    return [
        (
            "AutoML_Ridge",
            Pipeline([("scaler", StandardScaler()), ("model", Ridge(random_state=RANDOM_STATE))]),
            {"model__alpha": [1.0, 10.0, 50.0, 100.0]},
        ),
        (
            "AutoML_Lasso",
            Pipeline([("scaler", StandardScaler()), ("model", Lasso(random_state=RANDOM_STATE, max_iter=5000))]),
            {"model__alpha": [0.05, 0.25, 1.0, 3.0]},
        ),
        (
            "AutoML_ElasticNet",
            Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(random_state=RANDOM_STATE, max_iter=5000))]),
            {"model__alpha": [0.1, 0.5, 1.5], "model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
        (
            "AutoML_RandomForest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [120], "max_depth": [3, 5, 8], "min_samples_leaf": [3, 6]},
        ),
        (
            "AutoML_ExtraTrees",
            ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [120], "max_depth": [3, 5, 8], "min_samples_leaf": [3, 6]},
        ),
        (
            "AutoML_GradientBoosting",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"n_estimators": [80, 140], "learning_rate": [0.03, 0.06], "max_depth": [2, 3]},
        ),
        (
            "AutoML_HistGradientBoosting",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {"max_iter": [80, 140], "learning_rate": [0.03, 0.06], "max_depth": [3, 4]},
        ),
    ]


def eval_forecast(y_true: np.ndarray, y_pred: np.ndarray, current_price: np.ndarray, naive_mae: float) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-8, y_true))) * 100.0)
    mase = mae / naive_mae if naive_mae > 0 else 1.0

    # Directional accuracy: did predicted sign of (y_pred - current_price) match actual sign of (y_true - current_price)?
    actual_dir = np.sign(y_true - current_price)
    pred_dir = np.sign(y_pred - current_price)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_pct": round(mape, 2),
        "MASE": round(mase, 3),
        "Dir_Acc_pct": round(dir_acc, 1),
    }


def ets_walk_forward(full_prices: np.ndarray, split_idx: int, holdout_len: int, horizon: int) -> np.ndarray:
    """Expanding-window Holt-Winters damped Exponential Smoothing baseline."""
    preds = []
    for i in range(holdout_len):
        # Data up to origin idx (corresponding to target at split_idx + i)
        history = full_prices[: split_idx + i + 1]
        try:
            fit = ExponentialSmoothing(history, trend="add", damped_trend=True, seasonal=None).fit(optimized=True)
            fc = float(fit.forecast(horizon)[-1])
        except Exception:
            fc = float(history[-1])
        preds.append(fc)
    return np.array(preds)


def walk_forward_automl(estimator, X_all: pd.DataFrame, y_delta_all: np.ndarray, base_price_all: np.ndarray, split_idx: int, holdout_len: int) -> np.ndarray:
    """Refit selected AutoML estimator at each expanding origin across the holdout period."""
    preds = []
    for i in range(holdout_len):
        train_end = split_idx + i
        est = clone(estimator)
        est.fit(X_all.iloc[:train_end], y_delta_all[:train_end])
        pred_delta = float(est.predict(X_all.iloc[[train_end]])[0])
        preds.append(float(base_price_all[train_end]) + pred_delta)
    return np.array(preds)


def run_commodity_horizon(comm: str, comm_df: pd.DataFrame, horizon: int) -> tuple[list[dict], pd.DataFrame, pd.DataFrame, dict]:
    feat_df = make_features(comm_df, horizon=horizon)
    split_idx = len(feat_df) - HOLDOUT_WEEKS

    train_df = feat_df.iloc[:split_idx].copy()
    holdout_df = feat_df.iloc[split_idx:].copy()

    X_train, y_train_delta = train_df[FEATURE_COLS], train_df["target_delta"].values
    X_holdout, y_holdout_delta = holdout_df[FEATURE_COLS], holdout_df["target_delta"].values
    y_holdout_price = holdout_df["target_price"].values
    base_holdout_price = holdout_df["price_usd_mt"].values

    results = []
    naive_preds = holdout_df["baseline_naive"].values
    naive_mae = float(mean_absolute_error(y_holdout_price, naive_preds))

    # 1. Baselines
    results.append(
        {
            "commodity": comm,
            "horizon_weeks": horizon,
            "model": "Baseline_Naive_Persistence",
            "cv_mae": None,
            **eval_forecast(y_holdout_price, naive_preds, base_holdout_price, naive_mae),
            "best_params": "{}",
        }
    )
    results.append(
        {
            "commodity": comm,
            "horizon_weeks": horizon,
            "model": "Baseline_MA4",
            "cv_mae": None,
            **eval_forecast(y_holdout_price, holdout_df["baseline_ma4"].values, base_holdout_price, naive_mae),
            "best_params": '{"window": 4}',
        }
    )

    # Expanding-window Exponential Smoothing (ETS)
    ets_preds = ets_walk_forward(feat_df["price_usd_mt"].values, split_idx=split_idx, holdout_len=HOLDOUT_WEEKS, horizon=horizon)
    results.append(
        {
            "commodity": comm,
            "horizon_weeks": horizon,
            "model": "Baseline_HoltWinters_ETS",
            "cv_mae": None,
            **eval_forecast(y_holdout_price, ets_preds, base_holdout_price, naive_mae),
            "best_params": '{"trend": "add", "damped": true}',
        }
    )

    # 2. AutoML Grid Search with TimeSeriesSplit CV on training set
    tscv = TimeSeriesSplit(n_splits=5)
    best_name = None
    best_cv_mae = float("inf")
    best_estimator = None
    best_static_preds = None
    best_params = {}

    for name, estimator, param_grid in build_automl_candidates():
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        search.fit(X_train, y_train_delta)
        cv_mae = round(float(-search.best_score_), 2)
        pred_delta = search.predict(X_holdout)
        pred_price = base_holdout_price + pred_delta
        metrics = eval_forecast(y_holdout_price, pred_price, base_holdout_price, naive_mae)
        results.append(
            {
                "commodity": comm,
                "horizon_weeks": horizon,
                "model": name,
                "cv_mae": cv_mae,
                **metrics,
                "best_params": json.dumps(search.best_params_),
            }
        )
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_name = name
            best_estimator = search.best_estimator_
            best_static_preds = pred_price
            best_params = search.best_params_

    # 3. Expanding Walk-Forward Refit of the CV-Winning AutoML Model
    wf_preds = walk_forward_automl(
        best_estimator,
        feat_df[FEATURE_COLS],
        feat_df["target_delta"].values,
        feat_df["price_usd_mt"].values,
        split_idx=split_idx,
        holdout_len=HOLDOUT_WEEKS,
    )
    results.append(
        {
            "commodity": comm,
            "horizon_weeks": horizon,
            "model": f"{best_name}_WalkForward",
            "cv_mae": best_cv_mae,
            **eval_forecast(y_holdout_price, wf_preds, base_holdout_price, naive_mae),
            "best_params": json.dumps(best_params),
        }
    )

    # 4. Permutation Feature Importance on Holdout for CV-Winning Model
    perm = permutation_importance(best_estimator, X_holdout, y_holdout_delta, n_repeats=15, random_state=RANDOM_STATE, scoring="neg_mean_absolute_error")
    imp_df = pd.DataFrame(
        {
            "commodity": comm,
            "horizon_weeks": horizon,
            "model": best_name,
            "feature": FEATURE_COLS,
            "importance_mae_drop": np.round(perm.importances_mean, 4),
        }
    ).sort_values("importance_mae_drop", ascending=False)

    pred_df = pd.DataFrame(
        {
            "commodity": comm,
            "horizon_weeks": horizon,
            "target_date": holdout_df["target_date"].values,
            "actual_usd_mt": y_holdout_price,
            "baseline_naive": holdout_df["baseline_naive"].values,
            "baseline_ets": np.round(ets_preds, 2),
            "best_automl_model": best_name,
            "automl_static_pred": np.round(best_static_preds, 2),
            "automl_walkforward_pred": np.round(wf_preds, 2),
        }
    )

    meta = {
        "commodity": comm,
        "horizon_weeks": horizon,
        "train_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "train_range": f"{train_df['target_date'].min()} to {train_df['target_date'].max()}",
        "holdout_range": f"{holdout_df['target_date'].min()} to {holdout_df['target_date'].max()}",
        "selected_automl_model": best_name,
        "selected_cv_mae": best_cv_mae,
        "selected_best_params": best_params,
    }
    return results, pred_df, imp_df, meta


def plot_horizon(pred_df: pd.DataFrame, comp_df: pd.DataFrame, horizon: int, out_path: Path) -> None:
    sub_p = pred_df[pred_df["horizon_weeks"] == horizon]
    sub_c = comp_df[comp_df["horizon_weeks"] == horizon]
    commodities = ["Wheat", "Corn", "Soybeans"]

    fig, axes = plt.subplots(len(commodities), 2, figsize=(13.5, 4.0 * len(commodities)), dpi=150)
    for i, comm in enumerate(commodities):
        p = sub_p[sub_p["commodity"] == comm].copy()
        ax_ts = axes[i, 0]
        ax_ts.plot(p["target_date"], p["actual_usd_mt"], label="Actual", linewidth=2.2, color="#111111")
        ax_ts.plot(p["target_date"], p["baseline_naive"], label="Naive Baseline", linestyle="--", color="#7f7f7f")
        ax_ts.plot(p["target_date"], p["baseline_ets"], label="Holt-Winters ETS", linestyle=":", color="#1f77b4")
        best_lbl = p["best_automl_model"].iloc[0]
        ax_ts.plot(p["target_date"], p["automl_walkforward_pred"], label=f"{best_lbl} (Walk-Fwd)", linewidth=2.0, color="#d62728")
        ax_ts.set_title(f"{comm} ({horizon}-Week Ahead) — Holdout Forecast vs Actual", fontweight="bold")
        ax_ts.set_ylabel("USD / MT")
        tick_idx = list(range(0, len(p), 4))
        ax_ts.set_xticks(tick_idx)
        ax_ts.set_xticklabels([p["target_date"].iloc[k] for k in tick_idx], rotation=25, ha="right")
        ax_ts.grid(alpha=0.3)
        ax_ts.legend(fontsize=8)

        ax_bar = axes[i, 1]
        c = sub_c[sub_c["commodity"] == comm].sort_values("MAE")
        colors = [
            "#2ca02c" if "WalkForward" in m else ("#7f7f7f" if m.startswith("Baseline") else "#4c72b0")
            for m in c["model"]
        ]
        ax_bar.barh(c["model"], c["MAE"], color=colors)
        ax_bar.invert_yaxis()
        ax_bar.set_title(f"{comm} ({horizon}-Week Ahead) — Holdout MAE (USD/MT)", fontweight="bold")
        ax_bar.set_xlabel("MAE (Lower is Better)")
        ax_bar.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> None:
    sub = imp_df[imp_df["horizon_weeks"] == 4]
    commodities = ["Wheat", "Corn", "Soybeans"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    for ax, comm in zip(axes, commodities):
        top = sub[sub["commodity"] == comm].head(8).sort_values("importance_mae_drop", ascending=True)
        ax.barh(top["feature"], top["importance_mae_drop"], color="#2E6B9E")
        ax.set_title(f"{comm} (4-Wk Ahead)\nTop Drivers ({top['model'].iloc[0]})", fontweight="bold", fontsize=10)
        ax.set_xlabel("Holdout Permutation Importance (MAE)")
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "weekly_commodity_prices.csv"
    reports_dir = root / "reports"
    exp_dir = root / "experiments"
    reports_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    dataset_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()

    all_results, all_preds, all_imps, meta_runs = [], [], [], []
    for horizon in HORIZONS:
        for comm in ["Wheat", "Corn", "Soybeans"]:
            grp = df[df["commodity"] == comm]
            res, pred_df, imp_df, meta = run_commodity_horizon(comm, grp, horizon=horizon)
            all_results.extend(res)
            all_preds.append(pred_df)
            all_imps.append(imp_df)
            meta_runs.append(meta)

    comp_df = pd.DataFrame(all_results)
    pred_all = pd.concat(all_preds, ignore_index=True)
    imp_all = pd.concat(all_imps, ignore_index=True)

    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    pred_all.to_csv(reports_dir / "holdout_predictions.csv", index=False)
    imp_all.to_csv(reports_dir / "feature_importance.csv", index=False)

    plot_horizon(pred_all, comp_df, horizon=1, out_path=reports_dir / "forecast_comparison_h1.png")
    plot_horizon(pred_all, comp_df, horizon=4, out_path=reports_dir / "forecast_comparison_h4.png")
    plot_feature_importance(imp_all, out_path=reports_dir / "feature_importance.png")

    exp_log = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/weekly_commodity_prices.csv",
        "dataset_sha256": dataset_hash,
        "holdout_weeks": HOLDOUT_WEEKS,
        "horizons_weeks": HORIZONS,
        "cv_strategy": "TimeSeriesSplit(n_splits=5)",
        "random_state": RANDOM_STATE,
        "feature_columns": FEATURE_COLS,
        "runs": meta_runs,
        "results": all_results,
    }
    (exp_dir / "experiment_log.json").write_text(json.dumps(exp_log, indent=2), encoding="utf-8")

    print("=== SUMMARY: TOP 3 MODELS PER COMMODITY & HORIZON ===")
    top3 = comp_df.sort_values(["horizon_weeks", "commodity", "MAE"]).groupby(["horizon_weeks", "commodity"]).head(3)
    print(top3[["horizon_weeks", "commodity", "model", "MAE", "RMSE", "MAPE_pct", "MASE", "Dir_Acc_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()

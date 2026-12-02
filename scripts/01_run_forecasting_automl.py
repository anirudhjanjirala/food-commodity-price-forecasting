"""Reproducible Time-Series Baseline vs AutoML Forecasting Experiment with Holdout Evaluation."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HOLDOUT_WEEKS = 26
RANDOM_STATE = 42


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1e-8, y_true))) * 100.0)


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE_pct": round(mape(y_true, y_pred), 2),
    }


def make_features(series_df: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free lag, rolling, and calendar features to predict next week's price."""
    df = series_df.sort_values("date").copy()
    df["dt"] = pd.to_datetime(df["date"])

    for lag in [1, 2, 3, 4, 8, 12]:
        df[f"lag_{lag}"] = df["price_usd_mt"].shift(lag)

    df["roll_mean_4w"] = df["price_usd_mt"].rolling(4).mean()
    df["roll_std_4w"] = df["price_usd_mt"].rolling(4).std().fillna(0.0)
    df["roll_mean_12w"] = df["price_usd_mt"].rolling(12).mean()
    df["momentum_4w"] = df["price_usd_mt"] - df["lag_4"]

    week_num = df["dt"].dt.isocalendar().week.astype(int)
    df["month"] = df["dt"].dt.month
    df["sin_week"] = np.sin(2 * np.pi * week_num / 52.0)
    df["cos_week"] = np.cos(2 * np.pi * week_num / 52.0)

    # Target: next week's price (1-step-ahead forecast)
    df["target_next_week"] = df["price_usd_mt"].shift(-1)
    df["target_date"] = df["date"].shift(-1)

    # Naive & Moving-Average baselines aligned with target_next_week
    df["baseline_naive"] = df["price_usd_mt"]
    df["baseline_ma4"] = df["roll_mean_4w"]

    df = df.dropna().reset_index(drop=True)
    return df


def build_automl_candidates() -> list[tuple[str, object, dict]]:
    """Define candidate model families and hyperparameter grids for automated selection."""
    return [
        (
            "AutoML_Ridge",
            Pipeline([("scaler", StandardScaler()), ("model", Ridge(random_state=RANDOM_STATE))]),
            {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
        ),
        (
            "AutoML_Lasso",
            Pipeline([("scaler", StandardScaler()), ("model", Lasso(random_state=RANDOM_STATE, max_iter=5000))]),
            {"model__alpha": [0.05, 0.25, 1.0, 5.0]},
        ),
        (
            "AutoML_RandomForest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [4, 6, 10], "min_samples_leaf": [2, 5]},
        ),
        (
            "AutoML_ExtraTrees",
            ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"n_estimators": [100, 200], "max_depth": [4, 6, 10], "min_samples_leaf": [2, 5]},
        ),
        (
            "AutoML_GradientBoosting",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"n_estimators": [100, 200], "learning_rate": [0.03, 0.08], "max_depth": [2, 3]},
        ),
        (
            "AutoML_HistGradientBoosting",
            HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            {"max_iter": [100, 200], "learning_rate": [0.03, 0.08], "max_depth": [3, 5]},
        ),
    ]


def run_for_commodity(comm: str, comm_df: pd.DataFrame) -> tuple[list[dict], pd.DataFrame, dict]:
    feat_df = make_features(comm_df)
    feature_cols = [
        "price_usd_mt",
        "lag_1", "lag_2", "lag_3", "lag_4", "lag_8", "lag_12",
        "roll_mean_4w", "roll_std_4w", "roll_mean_12w", "momentum_4w",
        "month", "sin_week", "cos_week",
    ]

    train_df = feat_df.iloc[:-HOLDOUT_WEEKS].copy()
    holdout_df = feat_df.iloc[-HOLDOUT_WEEKS:].copy()

    X_train, y_train = train_df[feature_cols], train_df["target_next_week"].values
    X_holdout, y_holdout = holdout_df[feature_cols], holdout_df["target_next_week"].values

    results = []

    # 1. Baselines on Holdout
    naive_metrics = eval_metrics(y_holdout, holdout_df["baseline_naive"].values)
    results.append({"commodity": comm, "model": "Baseline_Naive_Persistence", "cv_mae": None, **naive_metrics, "best_params": "{}"})

    ma4_metrics = eval_metrics(y_holdout, holdout_df["baseline_ma4"].values)
    results.append({"commodity": comm, "model": "Baseline_MA4", "cv_mae": None, **ma4_metrics, "best_params": '{"window": 4}'})

    # 2. Automated Model Search + TimeSeriesSplit CV
    tscv = TimeSeriesSplit(n_splits=5)
    best_model_name = None
    best_cv_mae = float("inf")
    best_preds = None
    best_params_dict = {}

    for name, estimator, param_grid in build_automl_candidates():
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=tscv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        cv_mae = round(float(-search.best_score_), 2)
        preds = search.predict(X_holdout)
        m = eval_metrics(y_holdout, preds)
        results.append(
            {
                "commodity": comm,
                "model": name,
                "cv_mae": cv_mae,
                **m,
                "best_params": json.dumps(search.best_params_),
            }
        )
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_model_name = name
            best_preds = preds
            best_params_dict = search.best_params_

    pred_df = pd.DataFrame(
        {
            "commodity": comm,
            "target_date": holdout_df["target_date"].values,
            "actual_usd_mt": y_holdout,
            "baseline_naive": holdout_df["baseline_naive"].values,
            "baseline_ma4": holdout_df["baseline_ma4"].round(2).values,
            "best_automl_model": best_model_name,
            "best_automl_pred": np.round(best_preds, 2),
        }
    )

    exp_meta = {
        "commodity": comm,
        "train_rows": len(train_df),
        "holdout_rows": len(holdout_df),
        "train_range": f"{train_df['target_date'].min()} to {train_df['target_date'].max()}",
        "holdout_range": f"{holdout_df['target_date'].min()} to {holdout_df['target_date'].max()}",
        "selected_automl_model": best_model_name,
        "selected_cv_mae": best_cv_mae,
        "selected_best_params": best_params_dict,
        "feature_columns": feature_cols,
    }
    return results, pred_df, exp_meta


def plot_holdout(pred_all: pd.DataFrame, comp_df: pd.DataFrame, out_path: Path) -> None:
    commodities = pred_all["commodity"].unique()
    fig, axes = plt.subplots(len(commodities), 2, figsize=(13, 4.2 * len(commodities)), dpi=150)
    if len(commodities) == 1:
        axes = np.array([axes])

    for i, comm in enumerate(commodities):
        sub = pred_all[pred_all["commodity"] == comm].copy()
        ax_ts = axes[i, 0]
        ax_ts.plot(sub["target_date"], sub["actual_usd_mt"], label="Actual", linewidth=2.2, color="#111111")
        ax_ts.plot(sub["target_date"], sub["baseline_naive"], label="Naive Baseline", linestyle="--", color="#888888")
        ax_ts.plot(sub["target_date"], sub["baseline_ma4"], label="4-Wk MA Baseline", linestyle=":", color="#1f77b4")
        best_lbl = sub["best_automl_model"].iloc[0]
        ax_ts.plot(sub["target_date"], sub["best_automl_pred"], label=best_lbl, linewidth=2.0, color="#d62728")
        ax_ts.set_title(f"{comm} — Holdout Period Forecast vs Actual (26 Weeks)", fontweight="bold")
        ax_ts.set_ylabel("USD / MT")
        tick_idx = list(range(0, len(sub), 4))
        ax_ts.set_xticks(tick_idx)
        ax_ts.set_xticklabels([sub["target_date"].iloc[k] for k in tick_idx], rotation=25, ha="right")
        ax_ts.grid(alpha=0.3)
        ax_ts.legend(fontsize=8)

        ax_bar = axes[i, 1]
        c_sub = comp_df[comp_df["commodity"] == comm].sort_values("MAE")
        colors = ["#2ca02c" if m == best_lbl else ("#7f7f7f" if m.startswith("Baseline") else "#4c72b0") for m in c_sub["model"]]
        ax_bar.barh(c_sub["model"], c_sub["MAE"], color=colors)
        ax_bar.invert_yaxis()
        ax_bar.set_title(f"{comm} — Holdout MAE Comparison (Lower is Better)", fontweight="bold")
        ax_bar.set_xlabel("Holdout MAE (USD / MT)")
        ax_bar.grid(axis="x", alpha=0.3)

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

    all_results = []
    all_preds = []
    exp_metadata = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/weekly_commodity_prices.csv",
        "dataset_sha256": dataset_hash,
        "holdout_weeks": HOLDOUT_WEEKS,
        "cv_strategy": "TimeSeriesSplit(n_splits=5)",
        "random_state": RANDOM_STATE,
        "commodities": [],
    }

    for comm, grp in df.groupby("commodity"):
        res, pred_df, meta = run_for_commodity(comm, grp)
        all_results.extend(res)
        all_preds.append(pred_df)
        exp_metadata["commodities"].append(meta)

    comp_df = pd.DataFrame(all_results)
    pred_all = pd.concat(all_preds, ignore_index=True)

    comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    pred_all.to_csv(reports_dir / "holdout_predictions.csv", index=False)
    plot_holdout(pred_all, comp_df, reports_dir / "forecast_comparison.png")

    exp_metadata["results"] = all_results
    (exp_dir / "experiment_log.json").write_text(json.dumps(exp_metadata, indent=2), encoding="utf-8")

    print("=== HOLDOUT EVALUATION SUMMARY ===")
    print(comp_df[["commodity", "model", "cv_mae", "MAE", "RMSE", "MAPE_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()

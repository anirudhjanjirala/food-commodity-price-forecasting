"""Leakage-prevention, feature integrity, and reproducibility tests for forecasting pipeline."""

from pathlib import Path
import importlib.util
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load_forecast_module():
    spec = importlib.util.spec_from_file_location("fc", ROOT / "scripts" / "01_run_forecasting_automl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zero_future_leakage_in_features():
    mod = _load_forecast_module()
    df = pd.read_csv(ROOT / "data" / "weekly_commodity_prices.csv")
    wheat = df[df["commodity"] == "Wheat"].sort_values("date").reset_index(drop=True)

    feat_orig = mod.make_features(wheat, horizon=4)

    # Perturb a future price row near the end; earlier feature rows must remain bit-for-bit identical
    wheat_perturbed = wheat.copy()
    perturb_idx = len(wheat_perturbed) - 5
    wheat_perturbed.loc[perturb_idx, "price_usd_mt"] *= 1.5
    feat_pert = mod.make_features(wheat_perturbed, horizon=4)

    check_date = wheat.loc[perturb_idx - 10, "date"]
    row_orig = feat_orig[feat_orig["date"] == check_date][mod.FEATURE_COLS].iloc[0]
    row_pert = feat_pert[feat_pert["date"] == check_date][mod.FEATURE_COLS].iloc[0]
    assert (row_orig == row_pert).all()


def test_experiment_artifacts_and_metrics_valid():
    comp = pd.read_csv(ROOT / "reports" / "model_comparison.csv")
    assert set(comp["commodity"]) == {"Wheat", "Corn", "Soybeans"}
    assert set(comp["horizon_weeks"]) == {1, 4}
    assert (comp["MAE"] > 0).all()
    assert (comp["RMSE"] >= comp["MAE"]).all()

    log = json.loads((ROOT / "experiments" / "experiment_log.json").read_text(encoding="utf-8"))
    assert log["holdout_weeks"] == 26
    assert len(log["runs"]) == 6

"""Prepare weekly historical commodity price dataset for forecasting experiments."""

import hashlib
from pathlib import Path
import pandas as pd
import yfinance as yf

COMMODITIES = {
    "Soybeans": {"ticker": "ZS=F", "units_per_mt": 36.7437},
    "Wheat": {"ticker": "ZW=F", "units_per_mt": 36.7437},
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "weekly_commodity_prices.csv"

    # Prefer local cleaned CSV from Project 1 if available; otherwise fetch via yfinance
    sibling_clean = root.parent / "food-commodity-market-analysis" / "data" / "processed" / "commodity_prices_clean.csv"
    if sibling_clean.exists():
        df = pd.read_csv(sibling_clean)
        df = df[df["commodity"].isin(COMMODITIES.keys())].copy()
        df["date"] = pd.to_datetime(df["date"])
    else:
        frames = []
        for name, meta in COMMODITIES.items():
            raw = yf.download(meta["ticker"], start="2022-01-01", progress=False)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.reset_index()
            raw["commodity"] = name
            raw["price_usd_mt"] = ((raw["Close"] / 100.0) * meta["units_per_mt"]).round(2)
            frames.append(raw[["Date", "commodity", "price_usd_mt"]].rename(columns={"Date": "date"}))
        df = pd.concat(frames, ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])

    # Resample to weekly Friday averages to match weekly market reporting cadence
    weekly_frames = []
    for comm, grp in df.groupby("commodity"):
        w = (
            grp.set_index("date")["price_usd_mt"]
            .resample("W-FRI")
            .mean()
            .ffill()
            .round(2)
            .reset_index()
        )
        w["commodity"] = comm
        weekly_frames.append(w)

    weekly_df = pd.concat(weekly_frames, ignore_index=True)
    weekly_df["date"] = weekly_df["date"].dt.strftime("%Y-%m-%d")
    weekly_df = weekly_df[["date", "commodity", "price_usd_mt"]].sort_values(["commodity", "date"]).reset_index(drop=True)
    weekly_df.to_csv(out_path, index=False)

    print(f"Saved {len(weekly_df)} weekly rows to {out_path} (sha256={file_sha256(out_path)[:12]})")


if __name__ == "__main__":
    main()

"""Prepare weekly commodity + exogenous macro/FX/freight dataset for forecasting experiments."""

import hashlib
from pathlib import Path
import pandas as pd


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "weekly_commodity_prices.csv"

    src_clean = root.parent / "food-commodity-market-analysis" / "data" / "processed" / "commodity_prices_clean.csv"
    if not src_clean.exists():
        raise FileNotFoundError(f"Expected cleaned dataset at {src_clean}")

    df = pd.read_csv(src_clean)
    df = df[df["commodity"].isin(["Wheat", "Corn", "Soybeans"])].copy()
    df["date"] = pd.to_datetime(df["date"])

    # Pivot commodity prices to weekly Friday averages
    piv_comm = (
        df.pivot_table(index="date", columns="commodity", values="price_usd_mt", aggfunc="mean")
        .resample("W-FRI")
        .mean()
        .ffill()
        .round(2)
    )

    # Resample exogenous macro/FX drivers to the exact same weekly Friday calendar
    macro_cols = ["usd_inr", "usd_brl", "crude_oil_usd_bbl", "dxy_index"]
    macro_df = (
        df.groupby("date")[macro_cols]
        .first()
        .resample("W-FRI")
        .mean()
        .ffill()
        .round(4)
    )

    wide = piv_comm.join(macro_df, how="inner").reset_index()
    wide["soy_corn_ratio"] = (wide["Soybeans"] / wide["Corn"]).round(4)
    wide["wheat_corn_spread"] = (wide["Wheat"] - wide["Corn"]).round(2)

    # Melt back to tidy format with shared macro & cross-commodity columns
    melted = wide.melt(
        id_vars=["date", *macro_cols, "soy_corn_ratio", "wheat_corn_spread"],
        value_vars=["Wheat", "Corn", "Soybeans"],
        var_name="commodity",
        value_name="price_usd_mt",
    )
    melted["date"] = melted["date"].dt.strftime("%Y-%m-%d")
    melted = melted.sort_values(["commodity", "date"]).reset_index(drop=True)
    melted.to_csv(out_path, index=False)

    print(f"Saved {len(melted)} weekly rows across 3 commodities to {out_path} (sha256={file_sha256(out_path)[:12]})")


if __name__ == "__main__":
    main()

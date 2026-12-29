"""End-to-end causal feature pipeline combining technical, supply/demand, and macro data."""

from __future__ import annotations

import pandas as pd

from src.features.macro import MACRO_COLS, add_macro_features
from src.features.supply_demand import SUPPLY_COLS, add_supply_demand_features
from src.features.technical import TECHNICAL_COLS, add_technical_features

FEATURE_COLUMNS: list[str] = TECHNICAL_COLS + SUPPLY_COLS + MACRO_COLS


def build_feature_table(
    ohlcv: pd.DataFrame,
    supply: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build unified causal feature table indexed by [code, date]."""
    df = ohlcv.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["code"] = df["code"].astype(str).str.zfill(6)

    df = add_technical_features(df)
    df = add_supply_demand_features(df, supply)
    df = add_macro_features(df, macro)

    if universe is not None and not universe.empty:
        meta = universe[["code", "name", "asset_type", "sector"]].drop_duplicates("code").copy()
        meta["code"] = meta["code"].astype(str).str.zfill(6)
        df = df.merge(meta, on="code", how="left")
        df["name"] = df["name"].fillna(df["code"])
        df["asset_type"] = df["asset_type"].fillna("STOCK")
        df["sector"] = df["sector"].fillna("KOSPI200")
    else:
        df["name"] = df["code"]
        df["asset_type"] = "STOCK"
        df["sector"] = "KOSPI200"

    return df.sort_values(["code", "date"]).reset_index(drop=True)

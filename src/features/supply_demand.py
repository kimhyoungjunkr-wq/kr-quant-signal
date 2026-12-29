"""Causal foreign & institutional supply/demand features (1~4 week cumulative)."""

from __future__ import annotations

import numpy as np
import pandas as pd

SUPPLY_COLS: list[str] = [
    "foreign_flow_5d",
    "foreign_flow_10d",
    "foreign_flow_20d",
    "inst_flow_5d",
    "inst_flow_10d",
    "inst_flow_20d",
    "foreign_consec_days",
    "inst_consec_days",
]


def _consecutive_positive_days(series: pd.Series) -> pd.Series:
    pos = (series > 0).astype(int)
    # Count consecutive 1s strictly causally
    groups = (pos == 0).cumsum()
    return pos.groupby(groups).cumsum()


def add_supply_demand_features(df: pd.DataFrame, supply: pd.DataFrame | None) -> pd.DataFrame:
    """Merge investor flow and compute 1w/2w/4w cumulative net-buy intensity."""
    out = df.copy()
    if supply is not None and not supply.empty:
        sup = supply[["date", "code", "foreign_net_buy", "inst_net_buy"]].copy()
        sup["date"] = pd.to_datetime(sup["date"]).dt.normalize()
        sup["code"] = sup["code"].astype(str).str.zfill(6)
        out = out.merge(sup, on=["date", "code"], how="left")
    else:
        out["foreign_net_buy"] = 0.0
        out["inst_net_buy"] = 0.0

    out["foreign_net_buy"] = out["foreign_net_buy"].fillna(0.0)
    out["inst_net_buy"] = out["inst_net_buy"].fillna(0.0)

    out = out.sort_values(["code", "date"]).copy()
    denom = (out["avg_trading_value_20d"].replace(0.0, np.nan)).fillna(1.0)
    g = out.groupby("code", sort=False)

    for w in (5, 10, 20):
        f_sum = g["foreign_net_buy"].transform(lambda s, win=w: s.rolling(win, min_periods=1).sum())
        i_sum = g["inst_net_buy"].transform(lambda s, win=w: s.rolling(win, min_periods=1).sum())
        out[f"foreign_flow_{w}d"] = (f_sum / (denom * w)).clip(-5.0, 5.0)
        out[f"inst_flow_{w}d"] = (i_sum / (denom * w)).clip(-5.0, 5.0)

    out["foreign_consec_days"] = g["foreign_net_buy"].transform(_consecutive_positive_days)
    out["inst_consec_days"] = g["inst_net_buy"].transform(_consecutive_positive_days)
    return out

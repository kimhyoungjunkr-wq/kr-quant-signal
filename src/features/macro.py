"""Causal global macro features (US equities, SOX, VIX, USD/KRW)."""

from __future__ import annotations

import pandas as pd

MACRO_COLS: list[str] = [
    "sp500_ret_1d",
    "sp500_ret_5d",
    "sp500_ret_20d",
    "nasdaq_ret_1d",
    "nasdaq_ret_5d",
    "nasdaq_ret_20d",
    "sox_ret_1d",
    "sox_ret_5d",
    "sox_ret_20d",
    "usdkrw_ret_1d",
    "usdkrw_ret_5d",
    "usdkrw_ret_20d",
    "vix_level",
    "vix_chg_1d",
    "vix_chg_5d",
]


def add_macro_features(df: pd.DataFrame, macro: pd.DataFrame | None) -> pd.DataFrame:
    """Align US/global macro indicators onto KRX dates strictly without look-ahead.

    On KRX date `d` (features finalized before KRX `d+1` open at 08:25 KST),
    US market close on date `<= d` is already finalized, so backward merge_asof on `date`
    is strictly causal.
    """
    out = df.sort_values("date").copy()
    if macro is None or macro.empty:
        for col in MACRO_COLS:
            out[col] = 0.0
        return out.sort_values(["code", "date"]).reset_index(drop=True)

    m = macro.copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    m = m.sort_values("date").ffill()

    feat_m = pd.DataFrame({"date": m["date"]})
    for base in ("sp500", "nasdaq", "sox", "usdkrw"):
        if base in m.columns:
            for d in (1, 5, 20):
                feat_m[f"{base}_ret_{d}d"] = m[base].pct_change(d)
        else:
            for d in (1, 5, 20):
                feat_m[f"{base}_ret_{d}d"] = 0.0

    if "vix" in m.columns:
        feat_m["vix_level"] = m["vix"]
        feat_m["vix_chg_1d"] = m["vix"].diff(1)
        feat_m["vix_chg_5d"] = m["vix"].diff(5)
    else:
        feat_m["vix_level"] = 18.0
        feat_m["vix_chg_1d"] = 0.0
        feat_m["vix_chg_5d"] = 0.0

    merged = pd.merge_asof(
        out,
        feat_m.sort_values("date"),
        on="date",
        direction="backward",
    )
    for col in MACRO_COLS:
        merged[col] = merged[col].fillna(0.0)
    return merged.sort_values(["code", "date"]).reset_index(drop=True)

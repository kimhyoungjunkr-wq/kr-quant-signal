"""Rule-based quant pre-filters applied before ML ranking."""

from __future__ import annotations

import pandas as pd

from src.config import StrategyConfig


def apply_quant_rules(df: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """Return boolean Series indicating rows passing liquidity, volatility, and trend rules."""
    cond = (
        (df["avg_trading_value_20d"].fillna(0.0) >= cfg.universe.min_avg_trading_value_krw)
        & (df["close"].fillna(0.0) >= cfg.rules.min_price_krw)
        & (df["ret_1d"].abs().fillna(0.0) <= cfg.rules.max_daily_return_abs)
        & (df["vol_20d"].fillna(1.0) <= cfg.rules.max_volatility_20d)
        & (df["weekly_atr_14_pct"].notna())
        & (df["weekly_atr_14_pct"] > 0.0)
    )

    if cfg.rules.enable_trend_filter:
        # Exclude deep structural downtrends while allowing healthy pullbacks
        cond = cond & (df["ma120_disp"].fillna(-1.0) >= -0.12)

    return cond.fillna(False)

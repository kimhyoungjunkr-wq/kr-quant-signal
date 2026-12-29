"""Causal technical indicators optimized for 1~10 week swing horizons."""

from __future__ import annotations

import numpy as np
import pandas as pd

TECHNICAL_COLS: list[str] = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_40d",
    "ret_60d",
    "ret_130d",
    "ma20_disp",
    "ma60_disp",
    "ma120_disp",
    "ma200_disp",
    "high_52w_ratio",
    "rsi_14",
    "macd_hist_pct",
    "vol_20d",
    "vol_60d",
    "atr_14_pct",
    "weekly_atr_14_pct",
    "bb_pos_20",
    "bb_width_20",
    "vol_ratio_20d",
]


def add_technical_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal technical features per ticker.

    Input columns required: [date, code, open, high, low, close, volume, trading_value].
    """
    df = ohlcv.sort_values(["code", "date"]).copy()
    g = df.groupby("code", sort=False)

    # Multi-horizon returns (daily + 1w/2w/4w/8w/12w/26w)
    for d in (1, 5, 10, 20, 40, 60, 130):
        df[f"ret_{d}d"] = g["close"].pct_change(d)

    # Moving average disparities
    for w in (20, 60, 120, 200):
        ma = g["close"].transform(lambda s, win=w: s.rolling(win, min_periods=max(5, win // 2)).mean())
        df[f"ma{w}_disp"] = (df["close"] / ma) - 1.0

    # 52-week high ratio
    high_250 = g["high"].transform(lambda s: s.rolling(250, min_periods=20).max())
    df["high_52w_ratio"] = (df["close"] / high_250) - 1.0

    # RSI(14)
    delta = g["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.groupby(df["code"], sort=False).transform(
        lambda s: s.rolling(14, min_periods=14).mean()
    )
    avg_loss = loss.groupby(df["code"], sort=False).transform(
        lambda s: s.rolling(14, min_periods=14).mean()
    )
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    # MACD histogram normalized by close
    ema12 = g["close"].transform(lambda s: s.ewm(span=12, adjust=False).mean())
    ema26 = g["close"].transform(lambda s: s.ewm(span=26, adjust=False).mean())
    macd = ema12 - ema26
    signal = macd.groupby(df["code"], sort=False).transform(
        lambda s: s.ewm(span=9, adjust=False).mean()
    )
    df["macd_hist_pct"] = (macd - signal) / df["close"].replace(0.0, np.nan)

    # Historical volatility
    df["vol_20d"] = g["ret_1d"].transform(lambda s: s.rolling(20, min_periods=10).std())
    df["vol_60d"] = g["ret_1d"].transform(lambda s: s.rolling(60, min_periods=20).std())

    # Daily ATR(14) and Weekly ATR(14) proxy (5-day block true range rolling 14 weeks)
    prev_close = g["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.groupby(df["code"], sort=False).transform(
        lambda s: s.rolling(14, min_periods=7).mean()
    )
    df["atr_14_pct"] = atr14 / df["close"].replace(0.0, np.nan)

    # Rolling 5-day high/low true range averaged over 70 trading days (~14 weeks)
    high_5d = g["high"].transform(lambda s: s.rolling(5, min_periods=3).max())
    low_5d = g["low"].transform(lambda s: s.rolling(5, min_periods=3).min())
    prev_close_5d = g["close"].shift(5)
    w_tr = pd.concat(
        [
            (high_5d - low_5d).abs(),
            (high_5d - prev_close_5d).abs(),
            (low_5d - prev_close_5d).abs(),
        ],
        axis=1,
    ).max(axis=1)
    w_atr = w_tr.groupby(df["code"], sort=False).transform(
        lambda s: s.rolling(70, min_periods=15).mean()
    )
    df["weekly_atr_14_pct"] = (w_atr / df["close"].replace(0.0, np.nan)).fillna(
        df["atr_14_pct"] * np.sqrt(5.0)
    )

    # Bollinger bands (20d)
    ma20 = g["close"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    std20 = g["close"].transform(lambda s: s.rolling(20, min_periods=10).std())
    upper = ma20 + 2.0 * std20
    lower = ma20 - 2.0 * std20
    df["bb_pos_20"] = (df["close"] - lower) / (upper - lower).replace(0.0, np.nan)
    df["bb_width_20"] = (upper - lower) / ma20.replace(0.0, np.nan)

    # Liquidity & volume surge
    df["avg_trading_value_20d"] = g["trading_value"].transform(
        lambda s: s.rolling(20, min_periods=5).mean()
    )
    avg_vol_20 = g["volume"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["vol_ratio_20d"] = df["volume"] / avg_vol_20.replace(0.0, np.nan)

    # Daily price change (for UI red ▲ / blue ▼ display)
    df["price_change"] = df["close"] - prev_close
    df["price_change_pct"] = df["ret_1d"] * 100.0

    return df

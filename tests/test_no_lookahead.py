"""Tests guaranteeing zero look-ahead bias in features and Purged Walk-Forward splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.walk_forward import generate_purged_splits
from src.features.pipeline import FEATURE_COLUMNS, build_feature_table


def _make_synthetic_ohlcv(n_days: int = 320, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    rows = []
    for code, base_px in [("005930", 70000.0), ("069500", 35000.0)]:
        rets = rng.normal(0.0005, 0.015, size=n_days)
        close = base_px * np.cumprod(1.0 + rets)
        open_ = close * (1.0 + rng.normal(0, 0.004, size=n_days))
        high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0, 0.008, size=n_days)))
        low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0, 0.008, size=n_days)))
        vol = rng.integers(500_000, 3_000_000, size=n_days).astype(float)
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": open_[i],
                    "high": high[i],
                    "low": low[i],
                    "close": close[i],
                    "volume": vol[i],
                    "trading_value": close[i] * vol[i],
                }
            )
    return pd.DataFrame(rows)


def test_features_have_no_lookahead_bias() -> None:
    ohlcv_orig = _make_synthetic_ohlcv(n_days=320)
    cutoff_date = sorted(ohlcv_orig["date"].unique())[250]

    ohlcv_mutated = ohlcv_orig.copy()
    mask_future = ohlcv_mutated["date"] > cutoff_date
    ohlcv_mutated.loc[mask_future, ["open", "high", "low", "close"]] *= 3.5
    ohlcv_mutated.loc[mask_future, "volume"] *= 10.0
    ohlcv_mutated.loc[mask_future, "trading_value"] = (
        ohlcv_mutated.loc[mask_future, "close"] * ohlcv_mutated.loc[mask_future, "volume"]
    )

    f1 = build_feature_table(ohlcv_orig)
    f2 = build_feature_table(ohlcv_mutated)

    past1 = f1[f1["date"] <= cutoff_date].reset_index(drop=True)
    past2 = f2[f2["date"] <= cutoff_date].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        past1[FEATURE_COLUMNS],
        past2[FEATURE_COLUMNS],
        check_exact=False,
        atol=1e-12,
        rtol=1e-12,
    )


def test_purged_walk_forward_enforces_horizon_gap() -> None:
    dates = pd.bdate_range("2016-01-04", periods=2500)
    for horizon_weeks in (1, 4, 10):
        purge_days = horizon_weeks * 5
        folds = generate_purged_splits(
            dates,
            initial_train_years=4,
            step_months=6,
            purge_trading_days=purge_days,
        )
        assert len(folds) >= 5
        for fold in folds:
            train_idx = int(dates.get_loc(fold.train_end_date))
            test_idx = int(dates.get_loc(fold.test_start_date))
            assert (test_idx - train_idx - 1) == purge_days

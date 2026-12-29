"""Tests for user horizon (1~10w) & probability threshold validation and 20p history output."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.config import load_config
from src.features.pipeline import FEATURE_COLUMNS, build_feature_table
from src.strategy.model import compute_triple_barrier_labels, train_horizon_model
from src.strategy.signal_generator import generate_daily_signals


def _make_training_dataset(n_days: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    rows = []
    for code, drift in [("005930", 0.0012), ("000660", 0.0015), ("069500", 0.0006)]:
        rets = rng.normal(drift, 0.014, size=n_days)
        close = 50000.0 * np.cumprod(1.0 + rets)
        open_ = close * (1.0 + rng.normal(0, 0.003, size=n_days))
        high = np.maximum(open_, close) * 1.01
        low = np.minimum(open_, close) * 0.99
        vol = np.full(n_days, 1_000_000.0)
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
    return build_feature_table(pd.DataFrame(rows))


def test_config_rejects_out_of_range_horizon_weeks() -> None:
    with pytest.raises(ValidationError):
        load_config("config/strategy.yaml", horizon_weeks=0)
    with pytest.raises(ValidationError):
        load_config("config/strategy.yaml", horizon_weeks=11)


def test_signal_generator_applies_threshold_and_outputs_20_point_history() -> None:
    cfg = load_config("config/strategy.yaml", horizon_weeks=2, min_probability=0.50)
    feat_df = _make_training_dataset(n_days=260)

    models = {}
    for w in (1, 2):
        df_w = feat_df.copy()
        df_w["label"] = compute_triple_barrier_labels(df_w, w, cfg)
        models[w] = train_horizon_model(df_w, w, cfg, feature_cols=FEATURE_COLUMNS)

    payload_low = generate_daily_signals(feat_df, models, cfg)
    assert payload_low["config"]["horizon_weeks"] == 2
    assert len(payload_low["universe_signals"]) > 0

    first = payload_low["universe_signals"][0]
    assert len(first["prob_history_20"]["2"]) == 20
    # 2w barriers must be wider than 1w barriers by sqrt(2)
    assert first["barriers"]["2"]["stop_pct"] > first["barriers"]["1"]["stop_pct"]

    # High threshold filters out all recommendations
    cfg_high = load_config("config/strategy.yaml", horizon_weeks=2, min_probability=0.95)
    payload_high = generate_daily_signals(feat_df, models, cfg_high)
    assert len(payload_high["recommendations"]) == 0

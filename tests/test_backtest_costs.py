"""Tests for transaction costs, ETF tax exemption, intrabar stop-first rule, and time exits."""

from __future__ import annotations

import pandas as pd

from src.backtest.simulator import simulate_portfolio
from src.config import StrategyConfig


def _build_two_asset_oos(hit_both_same_day: bool = False) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=12)
    rows = []
    for code, asset_type in [("005930", "STOCK"), ("069500", "ETF")]:
        for i, d in enumerate(dates):
            px = 10000.0
            high = 10100.0
            low = 9900.0
            close = 10000.0
            if hit_both_same_day and i == 2:
                # Touches both stop-loss and take-profit on the same day
                low = 7000.0
                high = 15000.0
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "name": code,
                    "asset_type": asset_type,
                    "open": px,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": 1_000_000.0,
                    "trading_value": 10_000_000_000.0,
                    "weekly_atr_14_pct": 0.03,
                    "predicted_prob": 0.70 if i == 0 else 0.40,
                    "rule_pass": True,
                }
            )
    return pd.DataFrame(rows)


def test_etf_exempt_from_sell_tax_on_time_exit() -> None:
    cfg = StrategyConfig()
    df = _build_two_asset_oos(hit_both_same_day=False)
    sim = simulate_portfolio(df, cfg, horizon_weeks=1, min_probability=0.55)

    assert len(sim.trades) == 2
    stock_trade = sim.trades[sim.trades["asset_type"] == "STOCK"].iloc[0]
    etf_trade = sim.trades[sim.trades["asset_type"] == "ETF"].iloc[0]

    assert stock_trade["exit_reason"] == "TIME_EXIT"
    assert etf_trade["exit_reason"] == "TIME_EXIT"
    assert stock_trade["days_held"] == 5
    # ETF avoids 0.18% sell tax, so net return is strictly higher than STOCK
    assert etf_trade["net_return"] > stock_trade["net_return"]
    diff = etf_trade["net_return"] - stock_trade["net_return"]
    assert abs(diff - cfg.backtest.tax_rate) < 0.0005


def test_intrabar_tie_breaker_prefers_stop_loss() -> None:
    cfg = StrategyConfig()
    df = _build_two_asset_oos(hit_both_same_day=True)
    sim = simulate_portfolio(df, cfg, horizon_weeks=1, min_probability=0.55)

    assert len(sim.trades) == 2
    assert (sim.trades["exit_reason"] == "STOP_LOSS").all()
    assert (sim.trades["net_return"] < 0).all()

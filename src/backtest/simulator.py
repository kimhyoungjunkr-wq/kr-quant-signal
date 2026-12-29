"""Realistic portfolio backtest simulator with transaction costs, ETF tax split, and stops."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.strategy.model import compute_barrier_pcts
from src.strategy.rules import apply_quant_rules


@dataclass
class OpenPosition:
    code: str
    name: str
    asset_type: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    stop_price: float
    target_price: float
    predicted_prob: float
    days_held: int = 0


@dataclass
class SimulationResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    daily_returns: pd.Series


def simulate_portfolio(
    oos_df: pd.DataFrame,
    cfg: StrategyConfig,
    horizon_weeks: int | None = None,
    min_probability: float | None = None,
    initial_capital: float = 100_000_000.0,
) -> SimulationResult:
    """Simulate realistic trading on OOS predictions.

    - Signals observed at close of day `t` enter at `open` of day `t+1` (with slippage + commission).
    - Intrabar stop-loss vs take-profit tie-breaker is conservative (stop-loss first).
    - ETF exits pay 0% transaction tax; STOCK exits pay `cfg.backtest.tax_rate`.
    - Max holding period = `horizon_weeks * 5` trading days (time exit at close).
    """
    w = horizon_weeks if horizon_weeks is not None else cfg.prediction.horizon_weeks
    min_prob = min_probability if min_probability is not None else cfg.prediction.min_probability
    max_hold_days = w * 5

    df = ohlcv_ready = oos_df.sort_values(["date", "code"]).copy()
    if "rule_pass" not in df.columns:
        df["rule_pass"] = apply_quant_rules(df, cfg)

    all_dates = sorted(df["date"].unique())
    by_date: dict[pd.Timestamp, pd.DataFrame] = {
        dt: grp.set_index("code") for dt, grp in ohlcv_ready.groupby("date", sort=True)
    }

    cash = float(initial_capital)
    positions: dict[str, OpenPosition] = {}
    pending_entries: list[dict] = []
    equity_records: list[tuple[pd.Timestamp, float]] = []
    trade_records: list[dict] = []

    comm = cfg.backtest.commission_rate
    slip = cfg.backtest.slippage_rate
    stock_tax = cfg.backtest.tax_rate

    for dt in all_dates:
        day_frame = by_date[dt]

        # 1. Execute pending entries queued from previous close at today's Open
        for order in pending_entries:
            code = order["code"]
            if code in positions or len(positions) >= cfg.portfolio.max_positions:
                continue
            if code not in day_frame.index:
                continue
            row = day_frame.loc[code]
            open_px = float(row["open"])
            if not np.isfinite(open_px) or open_px <= 0:
                continue

            entry_px = open_px * (1.0 + slip)
            alloc_budget = min(cash, (initial_capital / cfg.portfolio.max_positions))
            # Leave room for entry commission
            usable = alloc_budget / (1.0 + comm)
            if usable < entry_px:
                continue
            shares = np.floor(usable / entry_px)
            if shares <= 0:
                continue
            cost_total = shares * entry_px * (1.0 + comm)
            if cost_total > cash:
                continue

            cash -= cost_total
            stop_px = entry_px * (1.0 - order["stop_pct"])
            target_px = entry_px * (1.0 + order["target_pct"])
            positions[code] = OpenPosition(
                code=code,
                name=order["name"],
                asset_type=order["asset_type"],
                entry_date=dt,
                entry_price=entry_px,
                shares=float(shares),
                stop_price=stop_px,
                target_price=target_px,
                predicted_prob=order["predicted_prob"],
                days_held=0,
            )
        pending_entries = []

        # 2. Evaluate stops, targets, and time-exits for open positions on day `dt`
        to_close: list[tuple[str, float, str]] = []
        for code, pos in positions.items():
            if code not in day_frame.index:
                pos.days_held += 1
                continue
            row = day_frame.loc[code]
            open_px = float(row["open"])
            high_px = float(row["high"])
            low_px = float(row["low"])
            close_px = float(row["close"])
            pos.days_held += 1

            # Conservative tie-breaker: stop-loss checked BEFORE take-profit
            if low_px <= pos.stop_price:
                raw_exit = min(open_px, pos.stop_price)
                to_close.append((code, raw_exit * (1.0 - slip), "STOP_LOSS"))
            elif high_px >= pos.target_price:
                raw_exit = max(open_px, pos.target_price)
                to_close.append((code, raw_exit * (1.0 - slip), "TAKE_PROFIT"))
            elif pos.days_held >= max_hold_days:
                to_close.append((code, close_px * (1.0 - slip), "TIME_EXIT"))

        for code, exit_px, reason in to_close:
            pos = positions.pop(code)
            tax_rate = stock_tax if str(pos.asset_type).upper() != "ETF" else 0.0
            gross_proceeds = pos.shares * exit_px
            exit_fee = gross_proceeds * (comm + tax_rate)
            net_proceeds = gross_proceeds - exit_fee
            cash += net_proceeds

            entry_cost = pos.shares * pos.entry_price * (1.0 + comm)
            net_ret = (net_proceeds / entry_cost) - 1.0
            trade_records.append(
                {
                    "code": pos.code,
                    "name": pos.name,
                    "asset_type": pos.asset_type,
                    "entry_date": pos.entry_date,
                    "exit_date": dt,
                    "days_held": pos.days_held,
                    "entry_price": pos.entry_price,
                    "exit_price": exit_px,
                    "predicted_prob": pos.predicted_prob,
                    "net_return": net_ret,
                    "exit_reason": reason,
                    "win": net_ret > 0.0,
                }
            )

        # 3. Mark-to-market equity at today's close
        mtm = cash
        for code, pos in positions.items():
            if code in day_frame.index:
                mtm += pos.shares * float(day_frame.loc[code]["close"])
            else:
                mtm += pos.shares * pos.entry_price
        equity_records.append((dt, mtm))

        # 4. Queue new signals for tomorrow's Open
        open_slots = cfg.portfolio.max_positions - len(positions)
        if open_slots > 0:
            cands = day_frame[
                (day_frame["rule_pass"])
                & (day_frame["predicted_prob"] >= min_prob)
            ].sort_values("predicted_prob", ascending=False)

            queued = 0
            for code, row in cands.iterrows():
                if code in positions:
                    continue
                stop_pct, target_pct = compute_barrier_pcts(float(row["weekly_atr_14_pct"]), w, cfg)
                pending_entries.append(
                    {
                        "code": str(code),
                        "name": str(row.get("name", code)),
                        "asset_type": str(row.get("asset_type", "STOCK")),
                        "predicted_prob": float(row["predicted_prob"]),
                        "stop_pct": float(stop_pct),
                        "target_pct": float(target_pct),
                    }
                )
                queued += 1
                if queued >= min(open_slots, cfg.portfolio.daily_top_n):
                    break

    eq_series = pd.Series(
        [v for _, v in equity_records],
        index=pd.DatetimeIndex([d for d, _ in equity_records]),
        name="strategy_equity",
    )
    daily_rets = eq_series.pct_change().fillna(0.0)
    trades_df = pd.DataFrame(trade_records)
    return SimulationResult(equity_curve=eq_series, trades=trades_df, daily_returns=daily_rets)

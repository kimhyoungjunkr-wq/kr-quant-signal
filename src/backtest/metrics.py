"""Performance metrics, probability calibration diagnostics, and quantstats HTML report."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.simulator import SimulationResult

logger = logging.getLogger(__name__)


def compute_metrics(
    sim: SimulationResult,
    benchmark_df: pd.DataFrame | None = None,
) -> dict:
    """Compute core quant metrics and benchmark comparison."""
    eq = sim.equity_curve
    rets = sim.daily_returns
    trades = sim.trades

    if eq.empty or len(eq) < 2:
        return {
            "total_return": 0.0,
            "cagr": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "trade_count": 0,
            "benchmark_cagr": 0.0,
            "alpha_cagr": 0.0,
            "calibration": [],
        }

    total_ret = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1.0 / 252.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0)

    std = float(rets.std(ddof=0))
    sharpe = float((rets.mean() / std) * np.sqrt(252.0)) if std > 0 else 0.0

    running_max = eq.cummax()
    drawdown = (eq / running_max) - 1.0
    mdd = float(drawdown.min())

    if trades.empty:
        win_rate = 0.0
        profit_factor = 0.0
        trade_count = 0
        calibration = []
    else:
        trade_count = len(trades)
        win_rate = float(trades["win"].mean())
        gains = float(trades.loc[trades["net_return"] > 0, "net_return"].sum())
        losses = float(-trades.loc[trades["net_return"] < 0, "net_return"].sum())
        profit_factor = float(gains / losses) if losses > 0 else (float("inf") if gains > 0 else 0.0)
        calibration = build_calibration_table(trades)

    bench_cagr = 0.0
    if benchmark_df is not None and not benchmark_df.empty:
        b = benchmark_df.copy()
        b["date"] = pd.to_datetime(b["date"]).dt.normalize()
        b = b.set_index("date")["close"].reindex(eq.index).ffill().dropna()
        if len(b) >= 2:
            bench_cagr = float((b.iloc[-1] / b.iloc[0]) ** (1.0 / years) - 1.0)

    return {
        "total_return": round(total_ret, 4),
        "cagr": round(cagr, 4),
        "sharpe": round(sharpe, 3),
        "mdd": round(mdd, 4),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else 99.0,
        "trade_count": trade_count,
        "benchmark_cagr": round(bench_cagr, 4),
        "alpha_cagr": round(cagr - bench_cagr, 4),
        "calibration": calibration,
    }


def build_calibration_table(trades: pd.DataFrame) -> list[dict]:
    """Compare predicted probability buckets against realized out-of-sample win rates."""
    bins = [(0.50, 0.55, "50~55%"), (0.55, 0.60, "55~60%"), (0.60, 0.65, "60~65%"), (0.65, 1.01, "65% 이상")]
    rows: list[dict] = []
    for lo, hi, label in bins:
        sub = trades[(trades["predicted_prob"] >= lo) & (trades["predicted_prob"] < hi)]
        rows.append(
            {
                "bucket": label,
                "count": len(sub),
                "actual_win_rate": round(float(sub["win"].mean()), 4) if not sub.empty else None,
            }
        )
    return rows


def export_quantstats_report(
    sim: SimulationResult,
    output_path: str | Path,
    benchmark_df: pd.DataFrame | None = None,
    title: str = "K-Quant Signal Backtest Report",
) -> Path | None:
    """Export an HTML performance report using quantstats if installed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import quantstats as qs

        bench_rets = None
        if benchmark_df is not None and not benchmark_df.empty:
            b = benchmark_df.copy()
            b["date"] = pd.to_datetime(b["date"]).dt.normalize()
            b_close = b.set_index("date")["close"].reindex(sim.daily_returns.index).ffill()
            bench_rets = b_close.pct_change().fillna(0.0)
            bench_rets.name = "KOSPI200"

        qs.reports.html(
            sim.daily_returns,
            benchmark=bench_rets,
            output=str(out),
            title=title,
        )
        return out
    except Exception as exc:
        logger.warning("quantstats HTML report generation failed (%s); skipping HTML export.", exc)
        return None

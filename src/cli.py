"""CLI entrypoint for kr-quant-signal: collect, train, backtest, signal, and notify."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date
from pathlib import Path

from src.backtest.metrics import compute_metrics, export_quantstats_report
from src.backtest.simulator import simulate_portfolio
from src.backtest.walk_forward import run_walk_forward
from src.config import load_config
from src.data.calendar import is_krx_trading_day
from src.data.collector import collect_all
from src.data.storage import DataStore
from src.features.pipeline import build_feature_table
from src.notify.base import create_notifier
from src.strategy.model import (
    compute_triple_barrier_labels,
    load_horizon_model,
    save_horizon_model,
    train_horizon_model,
)
from src.strategy.signal_generator import generate_daily_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_features(store: DataStore):
    ohlcv = store.load_df(store.ohlcv_path)
    if ohlcv is None or ohlcv.empty:
        raise RuntimeError("No OHLCV data found. Run `python -m src.cli collect` first.")
    supply = store.load_df(store.supply_path)
    macro = store.load_df(store.macro_path)
    universe = store.load_df(store.universe_path)
    return build_feature_table(ohlcv, supply=supply, macro=macro, universe=universe)


def cmd_collect(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    store = DataStore(args.data_dir)
    summary = collect_all(
        cfg,
        store,
        incremental=not args.full,
        max_tickers=args.max_tickers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    store = DataStore(args.data_dir)
    feat_df = _load_features(store)
    horizons = [args.horizon_weeks] if args.horizon_weeks else cfg.prediction.supported_horizons_weeks

    saved = {}
    for w in horizons:
        df_w = feat_df.copy()
        df_w["label"] = compute_triple_barrier_labels(df_w, w, cfg)
        artifact = train_horizon_model(df_w, w, cfg)
        path = save_horizon_model(artifact, args.models_dir)
        saved[str(w)] = str(path)
        logger.info("Saved %dw model to %s", w, path)
    print(json.dumps(saved, ensure_ascii=False, indent=2))


def cmd_backtest(args: argparse.Namespace) -> None:
    cfg = load_config(
        args.config,
        horizon_weeks=args.horizon_weeks,
        min_probability=args.min_prob,
    )
    store = DataStore(args.data_dir)
    feat_df = _load_features(store)
    bench_df = store.load_df(store.benchmark_path)

    oos_df = run_walk_forward(feat_df, cfg, horizon_weeks=cfg.prediction.horizon_weeks)
    sim = simulate_portfolio(
        oos_df,
        cfg,
        horizon_weeks=cfg.prediction.horizon_weeks,
        min_probability=cfg.prediction.min_probability,
    )
    metrics = compute_metrics(sim, benchmark_df=bench_df)

    if args.report:
        export_quantstats_report(
            sim,
            output_path=args.report,
            benchmark_df=bench_df,
            title=f"K-Quant Signal ({cfg.prediction.horizon_weeks}w, p>={cfg.prediction.min_probability:.2f})",
        )

    out_json = Path(args.web_data_dir) / "backtest.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Save compact equity curve for PWA chart
    eq_norm = (sim.equity_curve / sim.equity_curve.iloc[0] * 100.0) if not sim.equity_curve.empty else None
    bt_payload = {
        "horizon_weeks": cfg.prediction.horizon_weeks,
        "min_probability": cfg.prediction.min_probability,
        "metrics": metrics,
        "equity_curve": [
            {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
            for d, v in (eq_norm.items() if eq_norm is not None else [])
        ][::5],  # Weekly downsample for lightweight mobile chart
    }
    out_json.write_text(json.dumps(bt_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def cmd_signal(args: argparse.Namespace) -> None:
    if args.check_trading_day and not is_krx_trading_day(date.today()):
        logger.info("Today is not a KRX trading day; skipping signal generation.")
        return

    cfg = load_config(
        args.config,
        horizon_weeks=args.horizon_weeks,
        min_probability=args.min_prob,
        notify_channel=args.notify_channel,
    )
    store = DataStore(args.data_dir)
    feat_df = _load_features(store)

    models_by_week = {}
    for w in cfg.prediction.supported_horizons_weeks:
        try:
            models_by_week[w] = load_horizon_model(w, args.models_dir)
        except FileNotFoundError:
            continue
    if not models_by_week:
        raise RuntimeError(f"No trained models found in {args.models_dir}. Run `train` first.")

    market_flows = store.load_df(store.market_flows_path)
    payload = generate_daily_signals(feat_df, models_by_week, cfg, market_flows_df=market_flows)

    out_dir = Path(args.web_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    signals_path = out_dir / "signals.json"
    signals_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote signals JSON to %s (%d recommendations)", signals_path, len(payload["recommendations"]))

    target_codes = [item["code"] for item in payload.get("all_signals", [])]
    charts_payload = build_charts_payload(feat_df, target_codes=target_codes, lookback_days=220)
    charts_path = out_dir / "charts.json"
    charts_path.write_text(json.dumps(charts_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    logger.info("Wrote charts JSON to %s (%d tickers)", charts_path, len(charts_payload["tickers"]))

    if args.notify:
        notifier = create_notifier(cfg)
        res = notifier.send(payload, dry_run=args.dry_run)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(payload["recommendations"], ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kr-quant-signal")
    p.add_argument("--config", default="config/strategy.yaml")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--web-data-dir", default="web/data")

    sub = p.add_subparsers(dest="command", required=True)

    p_col = sub.add_parser("collect", help="Collect or incrementally update market data")
    p_col.add_argument("--full", action="store_true", help="Full 10y refresh instead of incremental")
    p_col.add_argument("--max-tickers", type=int, default=None)
    p_col.set_defaults(func=cmd_collect)

    p_tr = sub.add_parser("train", help="Train 1~10w multi-horizon calibrated LightGBM models")
    p_tr.add_argument("--horizon-weeks", type=int, default=None)
    p_tr.set_defaults(func=cmd_train)

    p_bt = sub.add_parser("backtest", help="Run Purged Walk-Forward backtest")
    p_bt.add_argument("--horizon-weeks", type=int, default=None)
    p_bt.add_argument("--min-prob", type=float, default=None)
    p_bt.add_argument("--report", default=None, help="Optional quantstats HTML output path")
    p_bt.set_defaults(func=cmd_backtest)

    p_sig = sub.add_parser("signal", help="Generate daily signals, export PWA JSON, and optionally notify")
    p_sig.add_argument("--horizon-weeks", type=int, default=None)
    p_sig.add_argument("--min-prob", type=float, default=None)
    p_sig.add_argument("--notify-channel", choices=["gemini_briefing", "kakao"], default=None)
    p_sig.add_argument("--notify", action="store_true")
    p_sig.add_argument("--dry-run", action="store_true")
    p_sig.add_argument("--check-trading-day", action="store_true")
    p_sig.set_defaults(func=cmd_signal)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

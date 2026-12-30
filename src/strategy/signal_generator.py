"""Daily multi-horizon signal generator with 20-point (4-week) probability history."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from src.config import StrategyConfig
from src.strategy.model import HorizonModelArtifact, compute_barrier_pcts, predict_calibrated_proba
from src.strategy.rules import apply_quant_rules


def _build_reasons(row: pd.Series) -> tuple[list[str], list[str]]:
    """Build concise tags and human-readable ML signal reasons from causal feature values."""
    tags: list[str] = []
    reasons: list[str] = []

    if str(row.get("asset_type", "")).upper() == "ETF":
        tags.append("거래세 면제")
        reasons.append("ETF 매도 거래세 0% — 왕복 거래비용 최소화 유리")

    f10 = float(row.get("foreign_flow_10d", 0.0) or 0.0)
    i10 = float(row.get("inst_flow_10d", 0.0) or 0.0)
    f_consec = int(row.get("foreign_consec_days", 0) or 0)
    if f10 > 0.02:
        tags.append(f"외인 {max(f_consec, 2)}일 순매수" if f_consec >= 2 else "외인 수급 유입")
        reasons.append(f"외국인 2주 누적 순매수 강도 양호 (+{f10 * 100:.1f}%)")
    if i10 > 0.02:
        tags.append("기관 순매수")
        reasons.append(f"기관 2주 누적 순매수 유입 (+{i10 * 100:.1f}%)")

    sox_1d = float(row.get("sox_ret_1d", 0.0) or 0.0) * 100.0
    if abs(sox_1d) >= 1.0:
        tags.append(f"SOX {sox_1d:+.1f}%")
        reasons.append(f"전일 필라델피아 반도체 지수(SOX) {sox_1d:+.2f}% 마감")

    ma120 = float(row.get("ma120_disp", 0.0) or 0.0) * 100.0
    if ma120 > 0:
        tags.append("120일선 상방")
        reasons.append(f"120일 이동평균선 대비 {ma120:+.1f}% 중기 추세 건전")

    rsi = float(row.get("rsi_14", 50.0) or 50.0)
    if 40 <= rsi <= 65:
        reasons.append(f"RSI(14) {rsi:.1f} — 과열 전 안정적 진입 구간")

    if not tags:
        tags.append("퀀트 필터 통과")
    if not reasons:
        reasons.append("다중 기술적 지표 및 글로벌 거시 결합 모델 상위 점수")

    return tags[:3], reasons[:3]


def _summarize_market_flows(
    market_flows_df: pd.DataFrame | None,
    horizons: list[int],
) -> dict[str, dict[str, float | int]]:
    """Compute cumulative KOSPI net-buy flows (in trillion KRW / 조원) for each horizon week."""
    if market_flows_df is None or market_flows_df.empty:
        return {}
    mf = market_flows_df.copy()
    mf["date"] = pd.to_datetime(mf["date"]).dt.normalize()
    mf = mf.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    out: dict[str, dict[str, float | int]] = {}
    for w in sorted(set(horizons)):
        n_days = w * 5
        sub = mf.tail(n_days)
        if sub.empty:
            continue
        out[str(w)] = {
            "days": len(sub),
            "foreign_tn": round(float(sub["foreign_net_buy"].sum()) / 1e12, 2),
            "inst_tn": round(float(sub["inst_net_buy"].sum()) / 1e12, 2),
            "indiv_tn": round(float(sub["indiv_net_buy"].sum()) / 1e12, 2),
        }
    return out


def generate_daily_signals(
    feature_df: pd.DataFrame,
    models_by_week: dict[int, HorizonModelArtifact],
    cfg: StrategyConfig,
    oos_win_by_week: dict[int, float] | None = None,
    market_flows_df: pd.DataFrame | None = None,
) -> dict:
    """Generate multi-horizon signal payload for both notifications and the mobile PWA.

    Includes:
    - All rule-passing tickers on the latest date with calibrated probabilities for each
      available horizon (1..10w) AND their past 20 trading days (4 weeks) probability history.
    - Filtered top-N recommendations for the active `cfg.prediction.horizon_weeks` and
      `cfg.prediction.min_probability`.
    """
    if feature_df.empty:
        raise ValueError("feature_df is empty; cannot generate signals.")

    df = feature_df.sort_values(["code", "date"]).copy()
    latest_date = pd.to_datetime(df["date"]).max()
    hist_pts = cfg.prediction.prob_history_points

    unique_dates = sorted(pd.to_datetime(df["date"]).unique())
    recent_dates = unique_dates[-hist_pts:]
    recent_df = df[df["date"].isin(recent_dates)].copy()

    # Predict calibrated probabilities for every loaded horizon across the recent 20-day window
    for w, artifact in sorted(models_by_week.items()):
        recent_df[f"prob_w{w}"] = predict_calibrated_proba(artifact, recent_df)

    latest_df = recent_df[recent_df["date"] == latest_date].copy()
    latest_df["rule_pass"] = apply_quant_rules(latest_df, cfg)

    # Market regime snapshot from latest row
    sample_row = latest_df.iloc[0]
    market = {
        "as_of_date": latest_date.strftime("%Y-%m-%d"),
        "nasdaq_ret_1d_pct": round(float(sample_row.get("nasdaq_ret_1d", 0.0) or 0.0) * 100.0, 2),
        "sox_ret_1d_pct": round(float(sample_row.get("sox_ret_1d", 0.0) or 0.0) * 100.0, 2),
        "sp500_ret_1d_pct": round(float(sample_row.get("sp500_ret_1d", 0.0) or 0.0) * 100.0, 2),
        "vix": round(float(sample_row.get("vix_level", 18.0) or 18.0), 1),
        "usdkrw_ret_1d_pct": round(float(sample_row.get("usdkrw_ret_1d", 0.0) or 0.0) * 100.0, 2),
    }

    # Pre-group recent 20-day history per ticker
    hist_by_code = {
        str(code): grp.sort_values("date")
        for code, grp in recent_df.groupby("code", sort=False)
    }

    items: list[dict] = []
    all_items: list[dict] = []
    for _, row in latest_df.iterrows():
        code = str(row["code"]).zfill(6)
        rule_pass = bool(row.get("rule_pass", False))
        w_atr = float(row.get("weekly_atr_14_pct", 0.03) or 0.03)
        close_px = float(row["close"])
        chg = float(row.get("price_change", 0.0) or 0.0)
        chg_pct = float(row.get("price_change_pct", 0.0) or 0.0)
        tags, reasons = _build_reasons(row)

        probs: dict[str, float] = {}
        prob_history_20: dict[str, list[float]] = {}
        barriers: dict[str, dict[str, float]] = {}

        code_hist = hist_by_code.get(code)
        for w in sorted(models_by_week.keys()):
            p_val = round(float(row[f"prob_w{w}"]) * 100.0, 1)
            probs[str(w)] = p_val
            if code_hist is not None and f"prob_w{w}" in code_hist.columns:
                series = [round(float(x) * 100.0, 1) for x in code_hist[f"prob_w{w}"].tail(hist_pts)]
                prob_history_20[str(w)] = series
            else:
                prob_history_20[str(w)] = [p_val]

            stop_p, target_p = compute_barrier_pcts(w_atr, w, cfg)
            barriers[str(w)] = {
                "stop_pct": round(float(stop_p) * 100.0, 1),
                "target_pct": round(float(target_p) * 100.0, 1),
            }

        entry = {
            "code": code,
            "name": str(row.get("name", code)),
            "asset_type": str(row.get("asset_type", "STOCK")),
            "sector": str(row.get("sector", "KOSPI200")),
            "price": round(close_px),
            "change": round(chg),
            "change_pct": round(chg_pct, 2),
            "weekly_atr_pct": round(w_atr * 100.0, 2),
            "rule_pass": rule_pass,
            "probs": probs,
            "prob_history_20": prob_history_20,
            "barriers": barriers,
            "tags": tags,
            "reasons": reasons,
        }
        all_items.append(entry)
        if rule_pass:
            items.append(entry)

    # Filter active recommendations for configured horizon & min_probability
    active_w = str(cfg.prediction.horizon_weeks)
    min_prob_pct = round(cfg.prediction.min_probability * 100.0, 2)
    recommendations = [
        item for item in items if item["probs"].get(active_w, 0.0) >= min_prob_pct
    ]
    recommendations.sort(key=lambda x: x["probs"].get(active_w, 0.0), reverse=True)
    recommendations = recommendations[: cfg.portfolio.daily_top_n]

    trained_dates = [
        str(getattr(m, "trained_at_utc", "") or "")[:10]
        for m in models_by_week.values()
        if getattr(m, "trained_at_utc", "")
    ]
    model_updated_at = max(trained_dates) if trained_dates else str(market.get("as_of_date", ""))

    return {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_updated_at": model_updated_at,
        "config": {
            "horizon_weeks": cfg.prediction.horizon_weeks,
            "min_probability": cfg.prediction.min_probability,
            "daily_top_n": cfg.portfolio.daily_top_n,
        },
        "market": market,
        "market_flows": _summarize_market_flows(market_flows_df, sorted(models_by_week.keys())),
        "oos_win_by_week": oos_win_by_week or {},
        "recommendations": recommendations,
        "universe_signals": items,
        "all_signals": all_items,
    }


def build_charts_payload(
    ohlcv_df: pd.DataFrame,
    target_codes: list[str] | set[str] | None = None,
    lookback_days: int = 220,
) -> dict:
    """Export compact daily OHLCV arrays for PWA candlestick/volume/MACD/RSI charts.

    Stores up to `lookback_days` trading days per ticker so client-side indicators
    (MA5/20/60/120, MACD 12/26/9, RSI 14/6) are warmed up even for a 10-week window.
    Each bar is `[date_str, open, high, low, close, volume]`.
    """
    if ohlcv_df is None or ohlcv_df.empty:
        return {
            "as_of_date": "",
            "columns": ["date", "open", "high", "low", "close", "volume"],
            "tickers": {},
        }

    df = ohlcv_df.copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if target_codes is not None:
        code_set = {str(c).zfill(6) for c in target_codes}
        df = df[df["code"].isin(code_set)]

    if df.empty:
        return {
            "as_of_date": "",
            "columns": ["date", "open", "high", "low", "close", "volume"],
            "tickers": {},
        }

    as_of_date = df["date"].max().strftime("%Y-%m-%d")
    tickers: dict[str, list[list]] = {}
    for code, grp in df.groupby("code", sort=True):
        sub = (
            grp.sort_values("date")
            .drop_duplicates(subset=["date"], keep="last")
            .tail(lookback_days)
        )
        bars: list[list] = []
        for _, r in sub.iterrows():
            o = float(r.get("open", 0.0) or 0.0)
            h = float(r.get("high", 0.0) or 0.0)
            l = float(r.get("low", 0.0) or 0.0)
            c = float(r.get("close", 0.0) or 0.0)
            v = int(float(r.get("volume", 0) or 0))
            if c <= 0:
                continue
            bars.append([r["date"].strftime("%Y-%m-%d"), round(o), round(h), round(l), round(c), v])
        if bars:
            tickers[str(code)] = bars

    return {
        "as_of_date": as_of_date,
        "columns": ["date", "open", "high", "low", "close", "volume"],
        "tickers": tickers,
    }


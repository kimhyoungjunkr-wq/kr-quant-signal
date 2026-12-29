"""Resilient Korean stock, ETF, supply/demand, macro, and benchmark data collector.

Primary OHLCV/macro sources prioritize FinanceDataReader and yfinance so collection works
reliably in headless cloud environments (GitHub Actions / VMs), while enriching with KRX
constituent lists and investor supply/demand flows via pykrx when accessible.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from src.config import StrategyConfig
from src.data.storage import DataStore

logger = logging.getLogger(__name__)

# Curated liquid KOSPI200 core constituents used as fallback (always guarantees major stocks)
FALLBACK_KOSPI200: list[tuple[str, str, str]] = [
    ("005930", "삼성전자", "반도체"),
    ("000660", "SK하이닉스", "반도체"),
    ("373220", "LG에너지솔루션", "2차전지"),
    ("207940", "삼성바이오로직스", "바이오"),
    ("005380", "현대차", "자동차"),
    ("000270", "기아", "자동차"),
    ("068270", "셀트리온", "바이오"),
    ("105560", "KB금융", "금융"),
    ("055550", "신한지주", "금융"),
    ("035420", "NAVER", "인터넷"),
    ("035720", "카카오", "인터넷"),
    ("005490", "POSCO홀딩스", "철강/소재"),
    ("028260", "삼성물산", "지주/건설"),
    ("012330", "현대모비스", "자동차부품"),
    ("032830", "삼성생명", "보험"),
    ("086790", "하나금융지주", "금융"),
    ("051910", "LG화학", "화학/소재"),
    ("006400", "삼성SDI", "2차전지"),
    ("066570", "LG전자", "전기전자"),
    ("012450", "한화에어로스페이스", "방산"),
    ("329180", "HD현대중공업", "조선"),
    ("009540", "HD한국조선해양", "조선"),
    ("042660", "한화오션", "조선"),
    ("034020", "두산에너빌리티", "에너지/원전"),
    ("015760", "한국전력", "유틸리티"),
    ("017670", "SK텔레콤", "통신"),
    ("030200", "KT", "통신"),
    ("009150", "삼성전기", "전자부품"),
    ("010130", "고려아연", "비철금속"),
    ("096770", "SK이노베이션", "에너지/화학"),
    ("003670", "포스코퓨처엠", "2차전지소재"),
    ("259960", "크래프톤", "게임"),
    ("316140", "우리금융지주", "금융"),
    ("024110", "기업은행", "금융"),
    ("138040", "메리츠금융지주", "금융"),
    ("000810", "삼성화재", "보험"),
    ("011200", "HMM", "해운"),
    ("003490", "대한항공", "항공"),
    ("033780", "KT&G", "필수소비재"),
    ("090430", "아모레퍼시픽", "화장품"),
    ("051900", "LG생활건강", "화장품"),
    ("018260", "삼성에스디에스", "IT서비스"),
    ("047050", "포스코인터내셔널", "상사"),
    ("010950", "S-Oil", "정유"),
    ("000100", "유한양행", "제약"),
    ("128940", "한미약품", "제약"),
    ("042700", "한미반도체", "반도체장비"),
    ("267260", "HD현대일렉트릭", "전력기기"),
    ("010120", "LS ELECTRIC", "전력기기"),
    ("064350", "현대로템", "방산"),
]

FALLBACK_ETFS: list[tuple[str, str, str]] = [
    ("069500", "KODEX 200", "ETF/지수"),
    ("102110", "TIGER 200", "ETF/지수"),
    ("229200", "KODEX 코스닥150", "ETF/지수"),
    ("133690", "TIGER 미국나스닥100", "ETF/해외지수"),
    ("360750", "TIGER 미국S&P500", "ETF/해외지수"),
    ("091160", "KODEX 반도체", "ETF/섹터"),
    ("305720", "KODEX 2차전지산업", "ETF/섹터"),
    ("091170", "KODEX 은행", "ETF/섹터"),
    ("381180", "TIGER 미국필라델피아반도체나스닥", "ETF/해외섹터"),
    ("148020", "KIWOOM 200", "ETF/지수"),
]

MACRO_YF_MAP: dict[str, str] = {
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "sox": "^SOX",
    "usdkrw": "KRW=X",
    "vix": "^VIX",
}


def _fetch_universe(cfg: StrategyConfig, max_tickers: int | None = None) -> pd.DataFrame:
    """Build KOSPI200 + top domestic ETF universe DataFrame."""
    rows: list[dict] = []
    seen: set[str] = set()

    def _add(code: str, name: str, asset_type: str, sector: str) -> None:
        c = str(code).zfill(6)
        if c in seen:
            return
        seen.add(c)
        rows.append({"code": c, "name": str(name), "asset_type": asset_type, "sector": sector})

    # 1) Try KOSPI200 constituents via pykrx first
    if cfg.universe.include_kospi200:
        got_k200 = False
        try:
            from pykrx import stock

            k200_codes = stock.get_index_portfolio_deposit_file("1028")
            if k200_codes:
                for c in k200_codes:
                    c_str = str(c).zfill(6)
                    try:
                        nm = stock.get_market_ticker_name(c_str) or c_str
                    except Exception:
                        nm = c_str
                    _add(c_str, nm, "STOCK", "KOSPI200")
                got_k200 = True
                logger.info("Loaded %d KOSPI200 constituents from pykrx.", len(k200_codes))
        except Exception as exc:
            logger.warning("pykrx KOSPI200 fetch failed (%s); trying fallback listing.", exc)

        # Fallback: curated liquid core (always includes 삼성전자) + FDR KRX market cap top
        if not got_k200:
            for code, name, sector in FALLBACK_KOSPI200:
                _add(code, name, "STOCK", sector)
            try:
                import FinanceDataReader as fdr

                krx = fdr.StockListing("KOSPI")
                if krx is not None and not krx.empty:
                    sort_col = "Marcap" if "Marcap" in krx.columns else ("Amount" if "Amount" in krx.columns else None)
                    if sort_col:
                        krx = krx.sort_values(sort_col, ascending=False)
                    for _, r in krx.head(120).iterrows():
                        code = str(r.get("Code", r.get("Symbol", ""))).zfill(6)
                        name = str(r.get("Name", code))
                        if len(code) == 6 and code.isdigit():
                            _add(code, name, "STOCK", "KOSPI200")
                    logger.info("Augmented KOSPI universe via FinanceDataReader (%d stocks total).", len(rows))
            except Exception as exc:
                logger.warning("FDR KOSPI listing failed (%s); using curated core list.", exc)

    # 2) Domestic ETFs
    if cfg.universe.etf_top_n > 0:
        got_etf = False
        try:
            import FinanceDataReader as fdr

            etf_df = fdr.StockListing("ETF/KR")
            if etf_df is not None and not etf_df.empty:
                sort_col = "Amount" if "Amount" in etf_df.columns else ("MarCap" if "MarCap" in etf_df.columns else None)
                if sort_col:
                    etf_df = etf_df.sort_values(sort_col, ascending=False)
                # Skip leveraged, inverse, and cash-parking/bond ETFs for equity swing stability
                name_col = "Name" if "Name" in etf_df.columns else "name"
                if name_col in etf_df.columns:
                    exclude_pat = "레버리지|인버스|2X|선물|곱버스|CD금리|KOFR|머니마켓|단기채|단기자금|MMF|국고채|통안채|종합채권|파킹|금리액티브|회사채|국채"
                    mask = ~etf_df[name_col].astype(str).str.contains(exclude_pat, na=False)
                    etf_df = etf_df[mask]
                for _, r in etf_df.head(cfg.universe.etf_top_n).iterrows():
                    code = str(r.get("Symbol", r.get("Code", ""))).zfill(6)
                    name = str(r.get(name_col, code))
                    if len(code) == 6 and code.isdigit():
                        _add(code, name, "ETF", "ETF")
                got_etf = True
                logger.info("Loaded ETFs via FinanceDataReader (total universe=%d).", len(rows))
        except Exception as exc:
            logger.warning("FDR ETF/KR listing failed (%s); using curated ETFs.", exc)

        if not got_etf:
            for code, name, sector in FALLBACK_ETFS[: cfg.universe.etf_top_n]:
                _add(code, name, "ETF", sector)

    uni_df = pd.DataFrame(rows)
    if max_tickers is not None and max_tickers > 0 and len(uni_df) > max_tickers:
        # Preserve a balanced mix of top stocks (incl. 삼성전자) and top ETFs
        stocks = uni_df[uni_df["asset_type"] == "STOCK"]
        etfs = uni_df[uni_df["asset_type"] == "ETF"]
        n_etf = min(len(etfs), max(1, max_tickers // 5)) if cfg.universe.etf_top_n > 0 else 0
        n_stock = max(1, max_tickers - n_etf)
        uni_df = pd.concat([stocks.head(n_stock), etfs.head(n_etf)], ignore_index=True)

    return uni_df.reset_index(drop=True)


def _normalize_ohlcv(df: pd.DataFrame, code: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "Date" not in out.columns and "date" not in out.columns:
        out = out.reset_index()
    col_map = {
        "Date": "date",
        "index": "date",
        "날짜": "date",
        "Open": "open",
        "시가": "open",
        "High": "high",
        "고가": "high",
        "Low": "low",
        "저가": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "종가": "close",
        "Volume": "volume",
        "거래량": "volume",
        "Amount": "trading_value",
        "거래대금": "trading_value",
    }
    out = out.rename(columns={k: v for k, v in col_map.items() if k in out.columns})
    required = ["date", "open", "high", "low", "close", "volume"]
    if any(c not in out.columns for c in required):
        return pd.DataFrame()

    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None).dt.normalize()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["date", "close"])
    out = out[out["close"] > 0]
    if out.empty:
        return pd.DataFrame()

    if "trading_value" in out.columns:
        tv = pd.to_numeric(out["trading_value"], errors="coerce")
        out["trading_value"] = tv.fillna(out["close"] * out["volume"])
    else:
        out["trading_value"] = out["close"] * out["volume"]

    out["code"] = str(code).zfill(6)
    return out[["date", "code", "open", "high", "low", "close", "volume", "trading_value"]].copy()


def _fetch_single_ohlcv(code: str, start_dt: date, end_dt: date) -> pd.DataFrame:
    s_str = start_dt.strftime("%Y-%m-%d")
    e_str = end_dt.strftime("%Y-%m-%d")

    # Primary: FinanceDataReader (Naver Finance backed, super fast & reliable for KRX)
    try:
        import FinanceDataReader as fdr

        raw = fdr.DataReader(code, s_str, e_str)
        norm = _normalize_ohlcv(raw, code)
        if not norm.empty:
            return norm
    except Exception as exc:
        logger.debug("FDR OHLCV failed for %s: %s", code, exc)

    # Fallback 1: yfinance (.KS then .KQ)
    try:
        import yfinance as yf

        end_plus = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
        for suffix in (".KS", ".KQ"):
            raw = yf.download(
                f"{code}{suffix}",
                start=s_str,
                end=end_plus,
                progress=False,
                auto_adjust=False,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                norm = _normalize_ohlcv(raw, code)
                if not norm.empty:
                    return norm
    except Exception as exc:
        logger.debug("yfinance OHLCV failed for %s: %s", code, exc)

    # Fallback 2: pykrx
    try:
        from pykrx import stock

        raw = stock.get_market_ohlcv_by_date(
            start_dt.strftime("%Y%m%d"),
            end_dt.strftime("%Y%m%d"),
            code,
        )
        norm = _normalize_ohlcv(raw, code)
        if not norm.empty:
            return norm
    except Exception as exc:
        logger.debug("pykrx OHLCV failed for %s: %s", code, exc)

    return pd.DataFrame()


def _fetch_supply_single(code: str, start_dt: date, end_dt: date) -> pd.DataFrame:
    try:
        from pykrx import stock

        raw = stock.get_market_trading_value_by_date(
            start_dt.strftime("%Y%m%d"),
            end_dt.strftime("%Y%m%d"),
            code,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        out = raw.reset_index()
        date_col = out.columns[0]
        f_col = "외국인합계" if "외국인합계" in out.columns else ("외국인" if "외국인" in out.columns else None)
        i_col = "기관합계" if "기관합계" in out.columns else None
        if f_col is None and i_col is None:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "date": pd.to_datetime(out[date_col]).dt.normalize(),
                "code": str(code).zfill(6),
                "foreign_net_buy": pd.to_numeric(out[f_col], errors="coerce").fillna(0.0) if f_col else 0.0,
                "inst_net_buy": pd.to_numeric(out[i_col], errors="coerce").fillna(0.0) if i_col else 0.0,
            }
        )
    except Exception:
        return pd.DataFrame()


def _fetch_macro(start_dt: date, end_dt: date) -> pd.DataFrame:
    s_str = start_dt.strftime("%Y-%m-%d")
    e_plus = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    series_map: dict[str, pd.Series] = {}

    try:
        import yfinance as yf

        for key, ticker in MACRO_YF_MAP.items():
            try:
                raw = yf.download(ticker, start=s_str, end=e_plus, progress=False, auto_adjust=False)
                if raw is not None and not raw.empty:
                    if isinstance(raw.columns, pd.MultiIndex):
                        raw.columns = raw.columns.get_level_values(0)
                    s = pd.to_numeric(raw["Close"], errors="coerce").dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                    s = s[~s.index.duplicated(keep="last")]
                    series_map[key] = s
            except Exception as exc:
                logger.warning("Macro fetch failed for %s (%s): %s", key, ticker, exc)
    except Exception as exc:
        logger.warning("yfinance unavailable for macro fetch: %s", exc)

    # Fallback via FinanceDataReader for missing macro series
    fdr_map = {"sp500": "US500", "nasdaq": "IXIC", "usdkrw": "USD/KRW", "vix": "VIX"}
    for key, sym in fdr_map.items():
        if key in series_map and not series_map[key].empty:
            continue
        try:
            import FinanceDataReader as fdr

            raw = fdr.DataReader(sym, s_str, end_dt.strftime("%Y-%m-%d"))
            if raw is not None and not raw.empty and "Close" in raw.columns:
                s = pd.to_numeric(raw["Close"], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                s = s[~s.index.duplicated(keep="last")]
                series_map[key] = s
        except Exception as exc:
            logger.debug("FDR macro fallback failed for %s (%s): %s", key, sym, exc)

    if not series_map:
        return pd.DataFrame()

    macro_df = pd.DataFrame(series_map).sort_index().ffill()
    macro_df.index.name = "date"
    return macro_df.reset_index()


def _fetch_benchmark(start_dt: date, end_dt: date) -> pd.DataFrame:
    # Prefer KOSPI200 index (^KS200) or KODEX 200 ETF (069500) fallback
    try:
        import yfinance as yf

        raw = yf.download(
            "^KS200",
            start=start_dt.strftime("%Y-%m-%d"),
            end=(end_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=False,
        )
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            s = pd.to_numeric(raw["Close"], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            return pd.DataFrame({"date": s.index, "close": s.values}).reset_index(drop=True)
    except Exception as exc:
        logger.debug("yfinance benchmark ^KS200 fetch failed: %s", exc)

    norm = _fetch_single_ohlcv("069500", start_dt, end_dt)
    if not norm.empty:
        return norm[["date", "close"]].reset_index(drop=True)
    return pd.DataFrame()


def _fetch_market_flows(start_dt: date, end_dt: date) -> pd.DataFrame:
    """Fetch KOSPI market-wide daily net buy value for foreign, institutional, and individual investors."""
    try:
        from pykrx import stock

        raw = stock.get_market_trading_value_by_date(
            start_dt.strftime("%Y%m%d"),
            end_dt.strftime("%Y%m%d"),
            "KOSPI",
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        out = raw.reset_index()
        date_col = out.columns[0]
        f_col = "외국인합계" if "외국인합계" in out.columns else ("외국인" if "외국인" in out.columns else None)
        i_col = "기관합계" if "기관합계" in out.columns else None
        p_col = "개인" if "개인" in out.columns else None
        if f_col is None and i_col is None and p_col is None:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "date": pd.to_datetime(out[date_col]).dt.normalize(),
                "foreign_net_buy": pd.to_numeric(out[f_col], errors="coerce").fillna(0.0) if f_col else 0.0,
                "inst_net_buy": pd.to_numeric(out[i_col], errors="coerce").fillna(0.0) if i_col else 0.0,
                "indiv_net_buy": pd.to_numeric(out[p_col], errors="coerce").fillna(0.0) if p_col else 0.0,
            }
        )
    except Exception as exc:
        logger.debug("KOSPI market flows fetch failed: %s", exc)
        return pd.DataFrame()


def collect_all(
    cfg: StrategyConfig,
    store: DataStore,
    incremental: bool = True,
    max_tickers: int | None = None,
) -> dict:
    """Collect universe, OHLCV, optional supply/demand, macro, and benchmark into Parquet."""
    end_dt = date.today()
    full_start_dt = end_dt - timedelta(days=int(cfg.universe.history_years * 365.25))

    uni_df = _fetch_universe(cfg, max_tickers=max_tickers)
    if uni_df.empty:
        raise RuntimeError("Failed to build universe list.")
    store.save_df(uni_df, store.universe_path)

    existing_ohlcv = store.load_df(store.ohlcv_path) if incremental else None
    last_dates: dict[str, date] = {}
    if existing_ohlcv is not None and not existing_ohlcv.empty:
        ex = existing_ohlcv.copy()
        ex["date"] = pd.to_datetime(ex["date"]).dt.date
        last_dates = ex.groupby("code")["date"].max().to_dict()

    ohlcv_chunks: list[pd.DataFrame] = []
    supply_chunks: list[pd.DataFrame] = []
    fetched_codes = 0
    supply_enabled = True

    for _, row in uni_df.iterrows():
        code = str(row["code"]).zfill(6)
        if incremental and code in last_dates:
            start_dt = max(full_start_dt, last_dates[code] - timedelta(days=7))
        else:
            start_dt = full_start_dt

        chunk = _fetch_single_ohlcv(code, start_dt, end_dt)
        if not chunk.empty:
            ohlcv_chunks.append(chunk)
            fetched_codes += 1

        # Try investor flows only if pykrx didn't already fail globally
        if supply_enabled and str(row["asset_type"]).upper() == "STOCK":
            sup = _fetch_supply_single(code, max(start_dt, end_dt - timedelta(days=120)), end_dt)
            if not sup.empty:
                supply_chunks.append(sup)
            elif len(supply_chunks) == 0 and fetched_codes >= 3:
                # Skip slow retries if KRX supply endpoint is blocked/unauthenticated
                supply_enabled = False
                logger.info("Investor flow endpoint unavailable; skipping supply/demand enrichment.")

    if ohlcv_chunks:
        ohlcv_all = store.merge_and_save(
            store.ohlcv_path,
            pd.concat(ohlcv_chunks, ignore_index=True),
            dedup_cols=["date", "code"],
            sort_cols=["code", "date"],
        )
    else:
        ohlcv_all = existing_ohlcv if existing_ohlcv is not None else pd.DataFrame()

    if ohlcv_all.empty:
        raise RuntimeError("No OHLCV data collected from any provider.")

    supply_rows = 0
    if supply_chunks:
        sup_all = store.merge_and_save(
            store.supply_path,
            pd.concat(supply_chunks, ignore_index=True),
            dedup_cols=["date", "code"],
            sort_cols=["code", "date"],
        )
        supply_rows = len(sup_all)

    # Macro & benchmark
    existing_macro = store.load_df(store.macro_path) if incremental else None
    macro_start = (
        max(full_start_dt, pd.to_datetime(existing_macro["date"]).max().date() - timedelta(days=7))
        if existing_macro is not None and not existing_macro.empty
        else full_start_dt
    )
    new_macro = _fetch_macro(macro_start, end_dt)
    macro_all = (
        store.merge_and_save(store.macro_path, new_macro, dedup_cols=["date"], sort_cols=["date"])
        if not new_macro.empty
        else (existing_macro if existing_macro is not None else pd.DataFrame())
    )

    existing_bench = store.load_df(store.benchmark_path) if incremental else None
    bench_start = (
        max(full_start_dt, pd.to_datetime(existing_bench["date"]).max().date() - timedelta(days=7))
        if existing_bench is not None and not existing_bench.empty
        else full_start_dt
    )
    new_bench = _fetch_benchmark(bench_start, end_dt)
    bench_all = (
        store.merge_and_save(store.benchmark_path, new_bench, dedup_cols=["date"], sort_cols=["date"])
        if not new_bench.empty
        else (existing_bench if existing_bench is not None else pd.DataFrame())
    )

    existing_mf = store.load_df(store.market_flows_path) if incremental else None
    mf_default_start = end_dt - timedelta(days=150)
    mf_start = (
        max(mf_default_start, pd.to_datetime(existing_mf["date"]).max().date() - timedelta(days=7))
        if existing_mf is not None and not existing_mf.empty
        else mf_default_start
    )
    new_mf = _fetch_market_flows(mf_start, end_dt)
    mf_all = (
        store.merge_and_save(store.market_flows_path, new_mf, dedup_cols=["date"], sort_cols=["date"])
        if not new_mf.empty
        else (existing_mf if existing_mf is not None else pd.DataFrame())
    )

    latest_ohlcv = pd.to_datetime(ohlcv_all["date"]).max().strftime("%Y-%m-%d")
    return {
        "universe_count": len(uni_df),
        "fetched_tickers": fetched_codes,
        "ohlcv_rows": len(ohlcv_all),
        "latest_date": latest_ohlcv,
        "supply_rows": supply_rows,
        "macro_rows": len(macro_all),
        "benchmark_rows": len(bench_all),
        "market_flows_rows": len(mf_all),
    }

"""Unit tests for src.data calendar, Parquet storage, and OHLCV normalization."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.data.calendar import is_krx_trading_day
from src.data.collector import _normalize_ohlcv
from src.data.storage import DataStore


def test_krx_calendar_weekends_and_holidays() -> None:
    assert is_krx_trading_day(date(2026, 12, 26)) is False  # Saturday
    assert is_krx_trading_day(date(2026, 12, 27)) is False  # Sunday
    assert is_krx_trading_day(date(2026, 12, 25)) is False  # Christmas
    assert is_krx_trading_day(date(2026, 12, 31)) is False  # Year-end closing
    assert is_krx_trading_day("2026-12-29") is True  # Tuesday


def test_datastore_merge_and_dedup(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    df1 = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-22", "2026-12-23"]),
            "code": ["5930", "5930"],
            "close": [70000.0, 71000.0],
        }
    )
    df2 = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-23", "2026-12-24"]),
            "code": ["005930", "005930"],
            "close": [71500.0, 72000.0],
        }
    )
    store.merge_and_save(store.ohlcv_path, df1, dedup_cols=["date", "code"], sort_cols=["code", "date"])
    merged = store.merge_and_save(store.ohlcv_path, df2, dedup_cols=["date", "code"], sort_cols=["code", "date"])

    assert len(merged) == 3
    assert set(merged["code"]) == {"005930"}
    assert float(merged.loc[merged["date"] == pd.Timestamp("2026-12-23"), "close"].iloc[0]) == 71500.0


def test_normalize_ohlcv_korean_and_english_columns() -> None:
    raw = pd.DataFrame(
        {
            "Open": [1000, 1050],
            "High": [1100, 1120],
            "Low": [980, 1010],
            "Close": [1040, 1090],
            "Volume": [50000, 60000],
        },
        index=pd.to_datetime(["2026-12-22", "2026-12-23"]),
    )
    norm = _normalize_ohlcv(raw, "005930")
    assert list(norm.columns) == ["date", "code", "open", "high", "low", "close", "volume", "trading_value"]
    assert len(norm) == 2
    assert float(norm["trading_value"].iloc[0]) == 1040.0 * 50000.0

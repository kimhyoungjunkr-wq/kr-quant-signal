"""Parquet storage manager for market data, supply/demand, macro, universe, and benchmark."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class DataStore:
    """Manages local Parquet caches consumed by CLI commands and GitHub Actions."""

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ohlcv_path = self.data_dir / "ohlcv.parquet"
        self.supply_path = self.data_dir / "supply.parquet"
        self.macro_path = self.data_dir / "macro.parquet"
        self.universe_path = self.data_dir / "universe.parquet"
        self.benchmark_path = self.data_dir / "benchmark.parquet"
        self.market_flows_path = self.data_dir / "market_flows.parquet"

    def load_df(self, path: str | Path) -> pd.DataFrame | None:
        p = Path(path)
        if not p.exists():
            return None
        df = pd.read_parquet(p)
        return df if not df.empty else None

    def save_df(self, df: pd.DataFrame, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        return p

    def merge_and_save(
        self,
        path: str | Path,
        new_df: pd.DataFrame,
        dedup_cols: list[str],
        sort_cols: list[str] | None = None,
    ) -> pd.DataFrame:
        existing = self.load_df(path)
        if existing is not None and not existing.empty and not new_df.empty:
            combined = pd.concat([existing, new_df], ignore_index=True)
        elif not new_df.empty:
            combined = new_df.copy()
        elif existing is not None:
            combined = existing.copy()
        else:
            return pd.DataFrame()

        if "date" in combined.columns:
            combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
        if "code" in combined.columns:
            combined["code"] = combined["code"].astype(str).str.zfill(6)

        combined = combined.drop_duplicates(subset=dedup_cols, keep="last")
        if sort_cols:
            combined = combined.sort_values(sort_cols)
        combined = combined.reset_index(drop=True)
        self.save_df(combined, path)
        return combined

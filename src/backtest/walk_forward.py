"""Purged Expanding Walk-Forward cross-validation engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import StrategyConfig
from src.features.pipeline import FEATURE_COLUMNS
from src.strategy.model import (
    compute_triple_barrier_labels,
    predict_calibrated_proba,
    train_horizon_model,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PurgedFold:
    fold_id: int
    train_end_date: pd.Timestamp
    test_start_date: pd.Timestamp
    test_end_date: pd.Timestamp
    purge_trading_days: int


def generate_purged_splits(
    unique_dates: pd.DatetimeIndex | np.ndarray,
    initial_train_years: int = 4,
    step_months: int = 6,
    purge_trading_days: int = 20,
) -> list[PurgedFold]:
    """Generate expanding-window walk-forward folds with a strict purge gap.

    Guarantees that `test_start_date` is strictly at least `purge_trading_days`
    trading days after `train_end_date`, preventing multi-week label leakage.
    """
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(unique_dates).unique()))
    if len(dates) == 0:
        return []

    first_date = dates[0]
    first_test_target = first_date + pd.DateOffset(years=initial_train_years)
    test_start_idx = int(dates.searchsorted(first_test_target))
    step_days = max(20, int(step_months * 21))

    folds: list[PurgedFold] = []
    fold_id = 0
    while test_start_idx < len(dates):
        train_end_idx = test_start_idx - purge_trading_days - 1
        if train_end_idx < 60:
            test_start_idx += step_days
            continue
        test_end_idx = min(len(dates) - 1, test_start_idx + step_days - 1)
        folds.append(
            PurgedFold(
                fold_id=fold_id,
                train_end_date=dates[train_end_idx],
                test_start_date=dates[test_start_idx],
                test_end_date=dates[test_end_idx],
                purge_trading_days=purge_trading_days,
            )
        )
        fold_id += 1
        test_start_idx = test_end_idx + 1

    return folds


def run_walk_forward(
    feature_df: pd.DataFrame,
    cfg: StrategyConfig,
    horizon_weeks: int | None = None,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Execute Purged Walk-Forward training and collect pure Out-of-Sample predictions."""
    w = horizon_weeks if horizon_weeks is not None else cfg.prediction.horizon_weeks
    cols = feature_cols or FEATURE_COLUMNS
    purge_days = w * 5

    df = feature_df.sort_values(["code", "date"]).copy()
    df["label"] = compute_triple_barrier_labels(df, w, cfg)

    folds = generate_purged_splits(
        df["date"].unique(),
        initial_train_years=cfg.backtest.initial_train_years,
        step_months=cfg.backtest.step_months,
        purge_trading_days=purge_days,
    )
    if not folds:
        raise ValueError("Not enough history to construct at least one Purged Walk-Forward fold.")

    oos_frames: list[pd.DataFrame] = []
    for fold in folds:
        train_slice = df[(df["date"] <= fold.train_end_date) & df["label"].notna()]
        test_slice = df[(df["date"] >= fold.test_start_date) & (df["date"] <= fold.test_end_date)].copy()
        if len(train_slice) < 100 or test_slice.empty:
            continue

        artifact = train_horizon_model(train_slice, w, cfg, feature_cols=cols)
        test_slice["predicted_prob"] = predict_calibrated_proba(artifact, test_slice)
        test_slice["fold_id"] = fold.fold_id
        oos_frames.append(test_slice)
        logger.info(
            "Fold %d (%dw): train<=%s (%d rows) | test %s..%s (%d rows)",
            fold.fold_id,
            w,
            fold.train_end_date.date(),
            len(train_slice),
            fold.test_start_date.date(),
            fold.test_end_date.date(),
            len(test_slice),
        )

    if not oos_frames:
        return pd.DataFrame()
    return pd.concat(oos_frames, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)

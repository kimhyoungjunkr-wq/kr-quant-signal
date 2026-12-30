"""Multi-horizon (1~10 weeks) LightGBM classifier with causal isotonic calibration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.config import StrategyConfig
from src.features.pipeline import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


def round_trip_cost(asset_type: str, cfg: StrategyConfig) -> float:
    """Return total round-trip transaction cost (commission + slippage + stock-only sell tax)."""
    tax = cfg.backtest.tax_rate if str(asset_type).upper() != "ETF" else 0.0
    return 2.0 * cfg.backtest.commission_rate + 2.0 * cfg.backtest.slippage_rate + tax


def compute_barrier_pcts(
    weekly_atr_pct: float | pd.Series,
    horizon_weeks: int,
    cfg: StrategyConfig,
) -> tuple[float | pd.Series, float | pd.Series]:
    """Compute horizon-scaled stop-loss and take-profit percentages."""
    scale = float(np.sqrt(horizon_weeks))
    stop_pct = weekly_atr_pct * cfg.portfolio.stop_loss_weekly_atr_mult * scale
    target_pct = weekly_atr_pct * cfg.portfolio.take_profit_weekly_atr_mult * scale
    if isinstance(stop_pct, pd.Series):
        stop_pct = stop_pct.clip(lower=0.02, upper=0.35)
        target_pct = target_pct.clip(lower=0.03, upper=0.60)
    else:
        stop_pct = float(np.clip(stop_pct, 0.02, 0.35))
        target_pct = float(np.clip(target_pct, 0.03, 0.60))
    return stop_pct, target_pct


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    horizon_weeks: int,
    cfg: StrategyConfig,
) -> pd.Series:
    """Compute Triple-Barrier binary labels for `horizon_weeks` (H = 5 * horizon_weeks days).

    Signal on date `t` enters at `open[t+1]`. Conservative intrabar tie-breaker:
    if both stop and target are touched on the same day, stop-loss (0) takes precedence.
    """
    h_days = horizon_weeks * 5
    labels = pd.Series(np.nan, index=df.index, dtype="float64")

    for _, grp in df.groupby("code", sort=False):
        idx = grp.index.to_numpy()
        n = len(grp)
        if n <= h_days + 1:
            continue

        opens = grp["open"].to_numpy(dtype=float)
        highs = grp["high"].to_numpy(dtype=float)
        lows = grp["low"].to_numpy(dtype=float)
        closes = grp["close"].to_numpy(dtype=float)
        w_atr = grp["weekly_atr_14_pct"].to_numpy(dtype=float)
        asset_type = str(grp["asset_type"].iloc[0]) if "asset_type" in grp.columns else "STOCK"
        cost = round_trip_cost(asset_type, cfg)
        scale = float(np.sqrt(horizon_weeks))

        grp_labels = np.full(n, np.nan, dtype=float)
        for i in range(n - h_days - 1):
            atr_val = w_atr[i]
            entry = opens[i + 1]
            if not np.isfinite(atr_val) or atr_val <= 0 or not np.isfinite(entry) or entry <= 0:
                continue

            stop_pct = float(np.clip(atr_val * cfg.portfolio.stop_loss_weekly_atr_mult * scale, 0.02, 0.35))
            target_pct = float(np.clip(atr_val * cfg.portfolio.take_profit_weekly_atr_mult * scale, 0.03, 0.60))
            stop_px = entry * (1.0 - stop_pct)
            target_px = entry * (1.0 + target_pct)

            hit: float | None = None
            end_i = i + h_days
            for k in range(i + 1, end_i + 1):
                if lows[k] <= stop_px:
                    hit = 0.0
                    break
                if highs[k] >= target_px:
                    hit = 1.0
                    break

            if hit is None:
                net_ret = (closes[end_i] / entry - 1.0) - cost
                hit = 1.0 if net_ret > 0.0 else 0.0

            grp_labels[i] = hit

        labels.iloc[idx] = grp_labels

    return labels


@dataclass
class HorizonModelArtifact:
    horizon_weeks: int
    feature_columns: list[str]
    model: lgb.LGBMClassifier
    calibrator: IsotonicRegression | None
    feature_importances: dict[str, float]
    trained_at_utc: str = ""


def train_horizon_model(
    train_df: pd.DataFrame,
    horizon_weeks: int,
    cfg: StrategyConfig,
    feature_cols: list[str] | None = None,
    random_state: int = 42,
) -> HorizonModelArtifact:
    """Train a LightGBM classifier and causally calibrate probabilities on a purged tail slice."""
    cols = feature_cols or FEATURE_COLUMNS
    valid = train_df.dropna(subset=["label"]).sort_values("date").copy()
    if len(valid) < 100:
        raise ValueError(f"Not enough training rows ({len(valid)}) for horizon={horizon_weeks}w")

    unique_dates = np.sort(valid["date"].unique())
    purge_days = horizon_weeks * 5
    calib_dates_n = max(20, int(len(unique_dates) * 0.15))

    use_calib = len(unique_dates) > (calib_dates_n + purge_days + 40)
    if use_calib:
        calib_start_dt = unique_dates[-calib_dates_n]
        fit_end_dt = unique_dates[-(calib_dates_n + purge_days)]
        fit_df = valid[valid["date"] <= fit_end_dt]
        calib_df = valid[valid["date"] >= calib_start_dt]
        if len(fit_df) < 80 or calib_df["label"].nunique() < 2:
            use_calib = False
            fit_df = valid
    else:
        fit_df = valid
        calib_df = pd.DataFrame()

    X_fit = fit_df[cols].astype(float)
    y_fit = fit_df["label"].astype(int)

    clf = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=30,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_fit, y_fit)

    calibrator: IsotonicRegression | None = None
    if use_calib and not calib_df.empty:
        raw_p = clf.predict_proba(calib_df[cols].astype(float))[:, 1]
        iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        iso.fit(raw_p, calib_df["label"].astype(int).to_numpy())
        calibrator = iso

    imp = dict(zip(cols, [float(x) for x in clf.feature_importances_]))
    return HorizonModelArtifact(
        horizon_weeks=horizon_weeks,
        feature_columns=list(cols),
        model=clf,
        calibrator=calibrator,
        feature_importances=imp,
        trained_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def predict_calibrated_proba(artifact: HorizonModelArtifact, df: pd.DataFrame) -> np.ndarray:
    """Predict calibrated upward probability for rows in df."""
    X = df[artifact.feature_columns].astype(float)
    raw = artifact.model.predict_proba(X)[:, 1]
    if artifact.calibrator is not None:
        cal = artifact.calibrator.transform(raw)
        return np.clip(0.8 * cal + 0.2 * raw, 0.01, 0.99)
    return np.clip(raw, 0.01, 0.99)


def save_horizon_model(artifact: HorizonModelArtifact, models_dir: str | Path = "models") -> Path:
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"lgbm_w{artifact.horizon_weeks}.joblib"
    joblib.dump(artifact, path)
    return path


def load_horizon_model(horizon_weeks: int, models_dir: str | Path = "models") -> HorizonModelArtifact:
    path = Path(models_dir) / f"lgbm_w{horizon_weeks}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    return joblib.load(path)

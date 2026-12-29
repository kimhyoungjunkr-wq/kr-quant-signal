"""Pydantic-validated configuration loader for kr-quant-signal."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class UniverseConfig(BaseModel):
    include_kospi200: bool = True
    etf_top_n: int = Field(default=50, ge=0, le=300)
    min_avg_trading_value_krw: float = Field(default=5_000_000_000, ge=0)
    history_years: int = Field(default=10, ge=1, le=20)


class PredictionConfig(BaseModel):
    horizon_weeks: int = Field(default=4, ge=1, le=10)
    supported_horizons_weeks: list[int] = Field(
        default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    )
    min_probability: float = Field(default=0.55, ge=0.50, le=0.95)
    prob_history_points: int = Field(default=20, ge=5, le=60)

    @field_validator("supported_horizons_weeks")
    @classmethod
    def validate_supported_horizons(cls, v: list[int]) -> list[int]:
        if not v or any(w < 1 or w > 10 for w in v):
            raise ValueError("supported_horizons_weeks must contain integers in 1..10")
        return sorted(set(v))

    @property
    def horizon_trading_days(self) -> int:
        return self.horizon_weeks * 5


class PortfolioConfig(BaseModel):
    max_positions: int = Field(default=7, ge=1, le=30)
    daily_top_n: int = Field(default=3, ge=1, le=15)
    stop_loss_weekly_atr_mult: float = Field(default=1.2, gt=0)
    take_profit_weekly_atr_mult: float = Field(default=2.0, gt=0)


class RulesConfig(BaseModel):
    enable_trend_filter: bool = True
    min_price_krw: float = Field(default=2000, ge=0)
    max_daily_return_abs: float = Field(default=0.25, gt=0, le=0.35)
    max_volatility_20d: float = Field(default=0.08, gt=0)


class NotifyConfig(BaseModel):
    channel: Literal["gemini_briefing", "kakao"] = "gemini_briefing"
    gemini_model: str = "gemini-2.5-flash"
    gdrive_folder_id: str = "1lJRcRliKYb-wuBv2tikmOpXtFvFa0-pu"
    gdrive_briefing_filename: str = "daily_briefing.md"
    pwa_url: str = ""


class BacktestConfig(BaseModel):
    initial_train_years: int = Field(default=4, ge=1, le=10)
    step_months: int = Field(default=6, ge=1, le=24)
    commission_rate: float = Field(default=0.00015, ge=0)
    tax_rate: float = Field(default=0.0018, ge=0)
    slippage_rate: float = Field(default=0.0005, ge=0)


class StrategyConfig(BaseModel):
    universe: UniverseConfig = Field(default_factory=UniverseConfig)
    prediction: PredictionConfig = Field(default_factory=PredictionConfig)
    portfolio: PortfolioConfig = Field(default_factory=PortfolioConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    notify: NotifyConfig = Field(default_factory=NotifyConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)


def load_config(
    path: str | Path = "config/strategy.yaml",
    horizon_weeks: int | None = None,
    min_probability: float | None = None,
    notify_channel: Literal["gemini_briefing", "kakao"] | None = None,
) -> StrategyConfig:
    """Load YAML config and apply optional runtime overrides."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    cfg = StrategyConfig.model_validate(raw or {})

    if horizon_weeks is not None:
        cfg.prediction = cfg.prediction.model_copy(update={"horizon_weeks": horizon_weeks})
        # Re-validate bounds
        PredictionConfig.model_validate(cfg.prediction.model_dump())
    if min_probability is not None:
        cfg.prediction = cfg.prediction.model_copy(update={"min_probability": min_probability})
        PredictionConfig.model_validate(cfg.prediction.model_dump())
    if notify_channel is not None:
        cfg.notify = cfg.notify.model_copy(update={"channel": notify_channel})
        NotifyConfig.model_validate(cfg.notify.model_dump())

    return cfg

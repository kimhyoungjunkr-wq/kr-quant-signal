"""Base notifier interface and 2-channel factory (kakao vs gemini_briefing)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.config import StrategyConfig


class BaseNotifier(ABC):
    """Common interface for daily signal notification channels."""

    @abstractmethod
    def send(self, signal_payload: dict, dry_run: bool = False) -> dict:
        """Deliver or publish the daily signal summary."""


def create_notifier(cfg: StrategyConfig) -> BaseNotifier:
    """Instantiate the configured notifier ('gemini_briefing' or 'kakao')."""
    if cfg.notify.channel == "kakao":
        from src.notify.kakao_sender import KakaoNotifier

        return KakaoNotifier(cfg)
    if cfg.notify.channel == "gemini_briefing":
        from src.notify.gemini_briefing import GeminiBriefingNotifier

        return GeminiBriefingNotifier(cfg)
    raise ValueError(f"Unsupported notify channel: {cfg.notify.channel}")

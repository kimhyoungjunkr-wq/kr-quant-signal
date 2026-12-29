"""Tests for 2-channel notifiers: KakaoTalk and Gemini AI Morning Briefing."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config import load_config
from src.notify.base import create_notifier
from src.notify.gemini_briefing import GeminiBriefingNotifier
from src.notify.kakao_auth import refresh_kakao_access_token
from src.notify.kakao_sender import KakaoNotifier, format_kakao_message


def _sample_payload(with_recs: bool = True) -> dict:
    recs = (
        [
            {
                "code": "005930",
                "name": "삼성전자",
                "price": 74200,
                "change": 1400,
                "change_pct": 1.92,
                "probs": {"4": 63.0},
                "prob_history_20": {"4": [57.0] * 19 + [63.0]},
                "barriers": {"4": {"stop_pct": 8.2, "target_pct": 13.6}},
                "reasons": ["외국인 2주 누적 순매수 양호"],
            }
        ]
        if with_recs
        else []
    )
    return {
        "generated_at_utc": "2026-12-28T23:20:00Z",
        "config": {
            "horizon_weeks": 4,
            "min_probability": 0.55,
            "daily_top_n": 3,
            "notify_channel": "gemini_briefing",
            "pwa_url": "https://example.github.io/kr-quant-signal/",
        },
        "market": {
            "as_of_date": "2026-12-28",
            "nasdaq_ret_1d_pct": 1.14,
            "sox_ret_1d_pct": 1.82,
            "sp500_ret_1d_pct": 0.85,
            "vix": 16.2,
            "usdkrw_ret_1d_pct": -0.32,
        },
        "recommendations": recs,
        "universe_signals": recs,
    }


def test_notifier_factory_switches_between_kakao_and_gemini() -> None:
    cfg_g = load_config("config/strategy.yaml", notify_channel="gemini_briefing")
    cfg_k = load_config("config/strategy.yaml", notify_channel="kakao")
    assert isinstance(create_notifier(cfg_g), GeminiBriefingNotifier)
    assert isinstance(create_notifier(cfg_k), KakaoNotifier)


def test_kakao_message_respects_limit_and_empty_cash_advice() -> None:
    msg_full = format_kakao_message(_sample_payload(True), max_chars=200)
    assert len(msg_full) <= 200
    assert "삼성전자" in msg_full

    msg_empty = format_kakao_message(_sample_payload(False), max_chars=300)
    assert "현금 보유 권장" in msg_empty


def test_gemini_briefing_notifier_writes_md_and_json_in_dry_run(tmp_path: Path) -> None:
    cfg = load_config("config/strategy.yaml", notify_channel="gemini_briefing")
    notifier = GeminiBriefingNotifier(cfg, out_dir=tmp_path)
    res = notifier.send(_sample_payload(True), dry_run=True)

    assert res["channel"] == "gemini_briefing"
    md_file = tmp_path / cfg.notify.gdrive_briefing_filename
    json_file = tmp_path / "briefing.json"
    assert md_file.exists()
    assert json_file.exists()
    assert "삼성전자" in md_file.read_text(encoding="utf-8")
    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["as_of_date"] == "2026-12-28"


def test_kakao_refresh_token_handles_rotation() -> None:
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"access_token": "acc_123", "refresh_token": "ref_new"}
    mock_resp.raise_for_status.return_value = None

    with patch("src.notify.kakao_auth.requests.post", return_value=mock_resp):
        tokens = refresh_kakao_access_token(rest_api_key="key", refresh_token="ref_old")
    assert tokens["access_token"] == "acc_123"
    assert tokens["refresh_token"] == "ref_new"

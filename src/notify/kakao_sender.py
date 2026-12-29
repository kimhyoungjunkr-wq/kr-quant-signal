"""KakaoTalk 'Send to Me' message formatter and sender."""

from __future__ import annotations

import json
import logging

import requests

from src.config import StrategyConfig
from src.notify.base import BaseNotifier
from src.notify.kakao_auth import refresh_kakao_access_token

logger = logging.getLogger(__name__)

KAKAO_MEMO_URL = "https://kapi.kakao.com/v2/api/talk/memo/default/send"
MAX_TEXT_LEN = 200  # Kakao default text template limit is 200 chars; list/feed allows more


def format_kakao_message(signal_payload: dict, max_chars: int = 900) -> str:
    """Format daily signal payload into a concise Korean KakaoTalk summary."""
    cfg = signal_payload["config"]
    market = signal_payload["market"]
    recs = signal_payload.get("recommendations", [])
    w = cfg["horizon_weeks"]
    min_p = round(cfg["min_probability"] * 100.0, 1)

    lines = [
        f"[퀀트 시그널] {market['as_of_date']} (장전)",
        f"설정: 보유 {w}주({w * 5}영업일) | 기준 ≥ {min_p}%",
        f"미국장: NASDAQ {market['nasdaq_ret_1d_pct']:+.1f}% | SOX {market['sox_ret_1d_pct']:+.1f}% | VIX {market['vix']}",
        "",
    ]

    if not recs:
        lines.append(f"금일 기준({w}주 / {min_p}%+) 충족 종목 없음.")
        lines.append("→ 현금 보유 권장")
    else:
        for idx, item in enumerate(recs, start=1):
            prob = item["probs"].get(str(w), 0.0)
            bar = item["barriers"].get(str(w), {})
            chg = item.get("change", 0)
            tri = "▲" if chg > 0 else ("▼" if chg < 0 else "-")
            lines.append(
                f"{idx}. {item['name']}({item['code']}) {prob:.1f}%"
            )
            lines.append(
                f"   현재 {item['price']:,}원({tri}{abs(item.get('change_pct', 0.0)):.1f}%) | 손절 -{bar.get('stop_pct', 0)}% / 익절 +{bar.get('target_pct', 0)}%"
            )

    lines.append("")
    lines.append("* 실매매는 미래에셋 M-STOCK에서 확인 후 실행")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    return text


class KakaoNotifier(BaseNotifier):
    """Send daily quant signals via Kakao Developers 'Send to Me' API."""

    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    def send(self, signal_payload: dict, dry_run: bool = False) -> dict:
        message = format_kakao_message(signal_payload, max_chars=MAX_TEXT_LEN)
        pwa_url = self.cfg.notify.pwa_url or "https://github.com"

        template_object = {
            "object_type": "text",
            "text": message,
            "link": {"web_url": pwa_url, "mobile_web_url": pwa_url},
            "button_title": "모바일 대시보드 열기",
        }

        if dry_run:
            return {"channel": "kakao", "dry_run": True, "message": message}

        tokens = refresh_kakao_access_token()
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}
        resp = requests.post(
            KAKAO_MEMO_URL,
            headers=headers,
            data={"template_object": json.dumps(template_object, ensure_ascii=False)},
            timeout=15,
        )
        resp.raise_for_status()
        return {
            "channel": "kakao",
            "dry_run": False,
            "status_code": resp.status_code,
            "rotated_refresh_token": "refresh_token" in tokens,
        }

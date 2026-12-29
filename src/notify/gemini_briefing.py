"""Gemini AI Morning Briefing generator + Google Drive daily_briefing.md sync."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from src.config import StrategyConfig
from src.notify.base import BaseNotifier
from src.notify.gdrive_uploader import upload_briefing_to_gdrive

logger = logging.getLogger(__name__)


def build_fallback_briefing(signal_payload: dict) -> str:
    """Deterministic structured Korean briefing used when GEMINI_API_KEY is absent."""
    cfg = signal_payload["config"]
    market = signal_payload["market"]
    recs = signal_payload.get("recommendations", [])
    w = cfg["horizon_weeks"]
    min_p = round(cfg["min_probability"] * 100.0, 1)

    lines = [
        f"# ☀️ {market['as_of_date']} 장전 AI 퀀트 모닝 브리핑",
        "",
        "## 1. 글로벌 시장 환경",
        f"- NASDAQ: **{market['nasdaq_ret_1d_pct']:+.2f}%** | SOX(반도체): **{market['sox_ret_1d_pct']:+.2f}%** | S&P500: **{market['sp500_ret_1d_pct']:+.2f}%**",
        f"- VIX: **{market['vix']}** | USD/KRW 변화: **{market['usdkrw_ret_1d_pct']:+.2f}%**",
        "",
        f"## 2. 오늘의 {w}주({w * 5}영업일) 스윙 추천 종목 (기준 확률 ≥ {min_p}%)",
    ]

    if not recs:
        lines.append(f"- 금일 기준({w}주 / {min_p}% 이상)을 충족하는 종목이 없습니다.")
        lines.append("- **권장 행동**: 억지 매매를 피하고 현금을 보유하세요.")
    else:
        for idx, item in enumerate(recs, start=1):
            prob = item["probs"].get(str(w), 0.0)
            hist = item.get("prob_history_20", {}).get(str(w), [prob])
            delta = round(hist[-1] - hist[0], 1) if len(hist) >= 2 else 0.0
            bar = item["barriers"].get(str(w), {})
            chg = item.get("change", 0)
            tri = "▲" if chg > 0 else ("▼" if chg < 0 else "-")
            lines.append(
                f"### {idx}. {item['name']} ({item['code']}) — 상승확률 **{prob:.1f}%**"
            )
            lines.append(
                f"- **현재가**: {item['price']:,}원 ({tri} {abs(chg):,}원 / {item.get('change_pct', 0.0):+.2f}%)"
            )
            lines.append(
                f"- **지난 4주(20영업일) 확률 추이**: {hist[0]:.1f}% → {hist[-1]:.1f}% ({delta:+.1f}%p)"
            )
            lines.append(
                f"- **예상 손절/익절폭**: 손절 `-{bar.get('stop_pct', 0)}%` / 익절 `+{bar.get('target_pct', 0)}%`"
            )
            if item.get("reasons"):
                lines.append(f"- **핵심 근거**: {' · '.join(item['reasons'])}")
            lines.append("")

    lines.append("---")
    lines.append("*실제 주문은 미래에셋 M-STOCK에서 확인 후 실행하며, 체결 단가는 모바일 PWA '보유종목' 탭에 기록하세요.*")
    return "\n".join(lines)


def generate_gemini_briefing_text(signal_payload: dict, model_name: str) -> tuple[str, bool]:
    """Generate a natural-language Korean morning briefing via Gemini API, with safe fallback."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.info("GEMINI_API_KEY not set; using deterministic fallback briefing.")
        return build_fallback_briefing(signal_payload), False

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        compact_data = {
            "date": signal_payload["market"]["as_of_date"],
            "market": signal_payload["market"],
            "config": signal_payload["config"],
            "recommendations": signal_payload.get("recommendations", []),
        }
        prompt = (
            "당신은 한국 주식(KOSPI200 + ETF) 퀀트 투자 어시스턴트입니다. "
            "아래 JSON 데이터를 바탕으로 개인 투자자가 아침 8시 25분에 휴대폰에서 30초 만에 읽을 수 있는 "
            "간결한 한국어 마크다운 모닝 브리핑을 작성하세요.\n"
            "- 반드시 포함할 내용: ① 글로벌 시장 요약 ② 추천 종목별 상승확률·현재가·등락폭(▲/▼)·지난 4주(20p) 확률 추이·예상 손절/익절폭·핵심 근거 "
            "③ 추천 종목이 없으면 현금 보유 권장.\n"
            "- 과장된 수익 보장 표현은 금지하고 데이터 근거만 명확히 서술하세요.\n\n"
            f"```json\n{json.dumps(compact_data, ensure_ascii=False, indent=2)}\n```"
        )
        resp = client.models.generate_content(model=model_name, contents=prompt)
        if resp and resp.text:
            return resp.text.strip(), True
    except Exception as exc:
        logger.warning("Gemini API briefing failed (%s); using fallback briefing.", exc)

    return build_fallback_briefing(signal_payload), False


class GeminiBriefingNotifier(BaseNotifier):
    """Create Gemini AI morning briefing, write PWA JSON + Markdown, and sync to Google Drive."""

    def __init__(self, cfg: StrategyConfig, out_dir: str | Path = "web/data") -> None:
        self.cfg = cfg
        self.out_dir = Path(out_dir)

    def send(self, signal_payload: dict, dry_run: bool = False) -> dict:
        text, used_llm = generate_gemini_briefing_text(signal_payload, self.cfg.notify.gemini_model)

        self.out_dir.mkdir(parents=True, exist_ok=True)
        md_path = self.out_dir / self.cfg.notify.gdrive_briefing_filename
        json_path = self.out_dir / "briefing.json"

        md_path.write_text(text, encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    "generated_at_utc": signal_payload["generated_at_utc"],
                    "as_of_date": signal_payload["market"]["as_of_date"],
                    "used_gemini_api": used_llm,
                    "model": self.cfg.notify.gemini_model,
                    "markdown": text,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        drive_result = {"uploaded": False, "dry_run": True}
        if not dry_run and self.cfg.notify.gdrive_folder_id:
            drive_result = upload_briefing_to_gdrive(
                md_path,
                folder_id=self.cfg.notify.gdrive_folder_id,
                filename=self.cfg.notify.gdrive_briefing_filename,
            )

        return {
            "channel": "gemini_briefing",
            "used_gemini_api": used_llm,
            "md_path": str(md_path),
            "json_path": str(json_path),
            "gdrive": drive_result,
            "dry_run": dry_run,
        }

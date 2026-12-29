# K-Quant Signal — 국내 주식 퀀트·ML 시그널 & 모바일 PWA

KOSPI200 + 주요 국내 ETF를 대상으로 **1~10주(주간 단위) 상승 확률**을 LightGBM + 인과적 확률 보정(Isotonic Calibration)으로 예측하고, 엄격한 **Purged Walk-Forward** 검증을 거친 시그널을 **모바일 PWA(GitHub Pages)**와 **알림 2택(제미나이 AI 브리핑 / 카카오톡)**으로 전달하는 서버비 0원 반자동 트레이딩 보조 프로그램입니다.

## 주요 기능
- **사용자 입력 파라미터 (`config/strategy.yaml` 또는 CLI / GitHub Actions)**
  - `horizon_weeks`: `1~10`주 (내부 환산 5~50영업일)
  - `min_probability`: 최소 상승 확률 임계값 (예: `0.55`)
  - `notify.channel`: `"gemini_briefing"` 또는 `"kakao"` (2택)
- **엄격한 백테스트 검증**: `horizon_weeks × 5` 거래일 Purge 격리 + 미래에셋 수수료·주식 거래세(ETF 면제 분기)·슬리피지(~0.31%) 반영 + `quantstats` HTML 리포트
- **모바일 웹(PWA)**: 1~10주 칩 & 확률 슬라이더 실시간 필터링, 현재가·등락폭(상승 빨강 `▲` / 하락 파랑 `▼`), **지난 4주(20영업일·20포인트) 확률 변화 미니 그래프**, **내 보유종목(실제 매수단가 LocalStorage 입력 & 확정 손절/익절가 계산)**

## 빠른 시작 (로컬 실행)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. 데이터 수집 (테스트 시 --max-tickers 20 가능)
python -m src.cli collect

# 2. 1~10주 멀티-호라이즌 모델 학습
python -m src.cli train

# 3. Purged Walk-Forward 백테스트 + quantstats HTML 리포트
python -m src.cli backtest --horizon-weeks 4 --min-prob 0.55 --report reports/backtest_w4.html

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

# 4. 오늘의 시그널 생성 + PWA JSON 출력 + 알림(dry-run)
python -m src.cli signal --horizon-weeks 4 --min-prob 0.55 --notify --dry-run
```

## GitHub Actions 무비용 자동화 설정
1. GitHub 저장소 **Settings → Secrets and variables → Actions**에 필요한 시크릿 등록:
   - **제미나이 브리핑 선택 시**: `GEMINI_API_KEY`, `GOOGLE_DRIVE_SERVICE_ACCOUNT_JSON` (Google Drive `08 트레이딩 프로그램` 폴더 공유 필요)
   - **카카오톡 선택 시**: `KAKAO_REST_API_KEY`, `KAKAO_REFRESH_TOKEN` (`python scripts/setup_kakao_oauth.py`로 1회 발급), (선택) `KAKAO_CLIENT_SECRET`
   - **(선택) KRX 수급 조회용**: `KRX_ID`, `KRX_PW`
2. **Settings → Pages → Source**를 **GitHub Actions**로 설정하면 평일 08:05 KST 자동 실행 후 모바일 PWA가 자동 배포됩니다.

## 휴대폰 Gemini 앱 '예약된 작업(일정)' 연동 방법
1. Gemini 앱 → **활동 보관(기록)** 켜기 + **연결된 앱 → Google Workspace(Drive)** 활성화 + 기기 알림 허용
2. Gemini 앱 채팅창에 아래 문장을 입력해 예약 등록:
   > `"매주 월~금 오전 8시 25분에 Google Drive의 '08 트레이딩 프로그램' 폴더에 있는 'daily_briefing.md' 파일을 읽어서 오늘의 추천 종목, 상승확률, 4주 확률 추이, 예상 손절/익절폭을 핵심만 정리해서 알려줘."`

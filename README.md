# K-Quant Signal

Multi-horizon (`1–10` weeks) quantitative & ML signal engine for KOSPI 200 stocks and top domestic ETFs.

## Algorithm Overview

### 1. Universe & Rule Pre-Filters
- **Universe**: KOSPI 200 constituents + top liquid domestic ETFs.
- **Filters** (applied prior to ML ranking):
  - 20-day average trading value $\ge$ 5B KRW, close $\ge$ 2,000 KRW
  - $|r_{1d}| \le 25\%$, 20-day return volatility $\le 8\%$
  - Medium-term trend filter (optional): $\text{close} / \text{SMA}_{120} - 1 \ge -12\%$

### 2. Causal Feature Pipeline (44 Features)
All features are computed strictly from data available on or before KRX close $t$.

- **Technical (21)** — [`src/features/technical.py`](src/features/technical.py)
  - Returns over $d \in \{1, 5, 10, 20, 40, 60, 130\}$ trading days
  - MA disparities: $\text{close} / \text{SMA}(w) - 1$ for $w \in \{20, 60, 120, 200\}$
  - 52-week high ratio: $\text{close} / \max_{250}(\text{high}) - 1$
  - $\text{RSI}(14)$ (SMA-based gain/loss ratio), $\text{MACD}(12,26,9)$ histogram / close
  - Realized volatility ($\sigma_{20d}, \sigma_{60d}$), Daily $\text{ATR}(14)/P$
  - Weekly $\text{ATR}(14)$ proxy: 5-day block True Range averaged over 70 trading days / close (fallback: $\text{ATR}_{14} \cdot \sqrt{5}$)
  - Bollinger Bands ($20d, \pm 2\sigma$): $\%B$ position & bandwidth
  - Volume ratio: $\text{volume} / \text{SMA}_{20}(\text{volume})$
- **Supply / Demand (8)** — [`src/features/supply_demand.py`](src/features/supply_demand.py)
  - Foreign & institutional cumulative net-buy intensity over $w \in \{5, 10, 20\}$ days:
    $$\text{flow}_w = \text{clip}\!\left(\frac{\sum_{i=0}^{w-1} \text{net\_buy}_{t-i}}{\text{ADV}_{20d} \cdot w},\ -5,\ 5\right)$$
  - Consecutive net-buy days (foreign, institutional)
- **Global Macro (15)** — [`src/features/macro.py`](src/features/macro.py)
  - S&P 500, NASDAQ, SOX, USD/KRW returns ($1d, 5d, 20d$), VIX level & $1d/5d$ changes
  - Aligned to KRX dates via backward `merge_asof` ($\text{date}_{\text{macro}} \le \text{date}_{\text{KRX}}$)

### 3. Labeling: Triple-Barrier Method
Implemented in [`src/strategy/model.py`](src/strategy/model.py) for each horizon $w \in [1, 10]$ weeks ($H = 5w$ trading days):

- **Entry**: `open[t+1]`
- **Dynamic Barriers** (scaled by $\sqrt{w}$):
  $$\text{stop\_pct} = \text{clip}(1.2 \cdot \text{wATR}_{14} \cdot \sqrt{w},\ 2\%,\ 35\%), \quad \text{target\_pct} = \text{clip}(2.0 \cdot \text{wATR}_{14} \cdot \sqrt{w},\ 3\%,\ 60\%)$$
- **Outcome**: `1` if target hits first, `0` if stop hits first (conservative intrabar tie-breaker: stop checked before target). On time expiry at $t+H$, `1` if $(\text{close}_{t+H} / \text{open}_{t+1} - 1) - \text{round\_trip\_cost} > 0$, else `0`.

### 4. Model & Causal Probability Calibration
- One `LGBMClassifier` per horizon (`n_estimators=250`, `lr=0.03`, `num_leaves=31`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_samples=30`, `reg_alpha=0.5`, `reg_lambda=1.0`).
- **Causal Isotonic Calibration**: `IsotonicRegression` fitted on the last 15% of training dates ($\ge 20$ days), separated from the LightGBM fit split by a $5w$-trading-day purge gap.
- **Blended Probability**:
  $$\hat{p} = \text{clip}(0.8 \cdot p_{\text{iso}} + 0.2 \cdot p_{\text{raw}},\ 0.01,\ 0.99)$$

### 5. Purged Walk-Forward Validation & Simulation
- **CV Engine** ([`src/backtest/walk_forward.py`](src/backtest/walk_forward.py)): Expanding window (4-year initial train, 6-month step) with a strict $5w$-day purge gap between `train_end` and `test_start` to prevent overlapping label leakage.
- **Simulator** ([`src/backtest/simulator.py`](src/backtest/simulator.py)):
  - Next-day `open[t+1]` fills with slippage (`0.05%`/side), commission (`0.015%`/side), and sell tax (`0.18%` for stocks, `0%` for ETFs; $\approx 0.31\%$ round-trip for stocks).
  - Max 7 concurrent equal-slot positions (top 3 daily signals above `min_probability`), stop-first intrabar tie-breaking, time exit at $5w$ days.
- **Metrics** ([`src/backtest/metrics.py`](src/backtest/metrics.py)): Total return, CAGR, annualized Sharpe ($\mu/\sigma \cdot \sqrt{252}$), MDD, win rate, profit factor, calibration buckets, and optional `quantstats` HTML report.

## Quick Start
```bash
pip install -e ".[dev]"
python -m src.cli collect
python -m src.cli train
python -m src.cli backtest --horizon-weeks 4 --min-prob 0.55 --report reports/backtest_w4.html
```

## References & External Libraries
- **Triple-Barrier Labeling & Purged Walk-Forward CV**: Marcos López de Prado, *Advances in Financial Machine Learning* (2018)
- **Technical Indicators**: J. Welles Wilder Jr., *New Concepts in Technical Trading Systems* (1978, RSI/ATR); Gerald Appel (1979, MACD); John Bollinger, *Bollinger on Bollinger Bands* (2001)
- **Gradient Boosting**: Guolin Ke et al., *LightGBM* (NeurIPS 2017)
- **Probability Calibration**: `scikit-learn` `IsotonicRegression`
- **Market Data**: `FinanceDataReader`, `yfinance` (`^GSPC`, `^IXIC`, `^SOX`, `KRW=X`, `^VIX`), `pykrx`
- **Backtest Reporting**: `quantstats`

#!/usr/bin/env python3
"""Refresh web/data/charts.json with latest 220d daily OHLCV via Naver Finance chart API.

Uses only the Python standard library so intraday GitHub Actions refreshes complete
in seconds without installing ML/data dependencies or requiring cached Parquet/models.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SIGNALS_PATH = Path("web/data/signals.json")
CHARTS_PATH = Path("web/data/charts.json")
LOOKBACK_DAYS = 220


def fetch_one(code: str, count: int = LOOKBACK_DAYS) -> tuple[str, list[list]]:
    url = (
        f"https://fchart.stock.naver.com/sise.nhn"
        f"?symbol={code}&timeframe=day&count={count}&requestType=0"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            xml_text = resp.read().decode("euc-kr", errors="replace")
        root = ET.fromstring(xml_text)
        bars: list[list] = []
        for item in root.findall(".//item"):
            parts = item.attrib.get("data", "").split("|")
            if len(parts) < 6:
                continue
            d_raw, o, h, l, c, v = parts[:6]
            if len(d_raw) != 8:
                continue
            d_iso = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
            o_i = int(float(o))
            h_i = int(float(h))
            l_i = int(float(l))
            c_i = int(float(c))
            v_i = int(float(v))
            if c_i <= 0:
                continue
            bars.append([d_iso, o_i, h_i, l_i, c_i, v_i])
        return code, bars
    except Exception as exc:
        print(f"WARN: failed to fetch {code}: {exc}", file=sys.stderr)
        return code, []


def main() -> int:
    if not SIGNALS_PATH.exists():
        print(f"ERROR: {SIGNALS_PATH} not found", file=sys.stderr)
        return 1

    sig = json.loads(SIGNALS_PATH.read_text(encoding="utf-8"))
    codes = sorted(
        {
            str(s.get("code", "")).strip().zfill(6)
            for s in sig.get("all_signals", [])
            if str(s.get("code", "")).strip()
        }
    )
    if not codes:
        print("ERROR: no ticker codes found in signals.json", file=sys.stderr)
        return 1

    # Preserve existing bars for any ticker whose live fetch temporarily fails.
    existing: dict[str, list[list]] = {}
    if CHARTS_PATH.exists():
        try:
            existing = json.loads(CHARTS_PATH.read_text(encoding="utf-8")).get("tickers", {}) or {}
        except Exception:
            existing = {}

    tickers: dict[str, list[list]] = {}
    as_of = ""
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for code, bars in ex.map(fetch_one, codes):
            if bars:
                tickers[code] = bars
                ok += 1
            elif code in existing:
                tickers[code] = existing[code]
            if code in tickers and tickers[code]:
                last_d = tickers[code][-1][0]
                if last_d > as_of:
                    as_of = last_d

    if ok == 0:
        print("ERROR: failed to fetch any ticker", file=sys.stderr)
        return 1

    payload = {
        "as_of_date": as_of,
        "columns": ["date", "open", "high", "low", "close", "volume"],
        "tickers": tickers,
    }
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    CHARTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHARTS_PATH.write_text(raw, encoding="utf-8")
    print(f"Updated {CHARTS_PATH}: {ok}/{len(codes)} fetched, as_of={as_of}, size={len(raw) / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

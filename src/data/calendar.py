"""KRX trading day calendar utility."""

from __future__ import annotations

from datetime import date, datetime


def is_krx_trading_day(target: date | datetime | str) -> bool:
    """Return True if `target` is a KRX regular trading day (excluding weekends & KR holidays)."""
    if isinstance(target, str):
        d = datetime.strptime(target[:10], "%Y-%m-%d").date()
    elif isinstance(target, datetime):
        d = target.date()
    else:
        d = target

    if d.weekday() >= 5:
        return False

    # KRX year-end closing day (Dec 31 is closed even on weekdays)
    if d.month == 12 and d.day == 31:
        return False

    try:
        import holidays

        kr_holidays = holidays.country_holidays("KR", years=d.year)
        if d in kr_holidays:
            return False
    except Exception:
        # Fallback for fixed major holidays if `holidays` package is unavailable
        if (d.month, d.day) in {(1, 1), (3, 1), (5, 5), (6, 6), (8, 15), (10, 3), (10, 9), (12, 25)}:
            return False

    return True

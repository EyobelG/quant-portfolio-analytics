"""FRED macro series via the public CSV endpoint.

`fredgraph.csv` requires no API key -- it's the same data the public FRED
graph pages render from. Good enough for a handful of fixed series; a real
FRED client with an API key would be needed for arbitrary ad-hoc lookups.
"""

from __future__ import annotations

from io import StringIO

import httpx
import pandas as pd
from cachetools import TTLCache, cached
from cachetools.keys import hashkey

_FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# (series id, display label, periods-per-year if it should show a YoY % change
# instead of its raw level -- "CPI went from 300 to 310" means nothing to a
# reader but "+3.3% YoY" does. CPIAUCSL is monthly (12/yr), not daily.)
_SERIES: tuple[tuple[str, str, int | None], ...] = (
    ("DFF", "Fed Funds Rate", None),
    ("DGS10", "10Y Treasury Yield", None),
    ("UNRATE", "Unemployment Rate", None),
    ("CPIAUCSL", "CPI (YoY)", 12),
)

# Macro series update daily at most (several monthly) -- no need to re-fetch
# more often than the price cache does.
_macro_cache: TTLCache = TTLCache(maxsize=1, ttl=3600)


def _fetch_series(series_id: str) -> pd.Series:
    resp = httpx.get(_FRED_CSV_URL, params={"id": series_id}, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(StringIO(resp.text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna().set_index("date")["value"]


@cached(cache=_macro_cache, key=lambda: hashkey("macro"))
def fetch_macro_series() -> list[dict]:
    """Latest value, 1y change, and a trimmed history for each watched series."""
    out = []
    for series_id, label, yoy_periods in _SERIES:
        try:
            s = _fetch_series(series_id)
        except Exception:
            continue
        if s.empty:
            continue

        if yoy_periods:
            yoy = s.pct_change(yoy_periods).dropna() * 100
            if yoy.empty:
                continue
            display = yoy.tail(500)
            latest = float(display.iloc[-1])
            unit = "%"
        else:
            display = s.tail(500)
            latest = float(display.iloc[-1])
            unit = "%"

        year_ago = display[display.index <= display.index[-1] - pd.Timedelta(days=365)]
        change_1y = latest - float(year_ago.iloc[-1]) if not year_ago.empty else None

        out.append(
            {
                "series_id": series_id,
                "label": label,
                "unit": unit,
                "latest": round(latest, 2),
                "change_1y": round(change_1y, 2) if change_1y is not None else None,
                "history": [
                    {"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)}
                    for d, v in display.items()
                ],
            }
        )
    return out

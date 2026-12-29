import pandas as pd
import yfinance as yf
from cachetools import TTLCache, cached
from cachetools.keys import hashkey

from app import sectors

# Cache price downloads for 1 hour so repeated requests for the same
# tickers/period don't hammer the yfinance/Yahoo endpoint.
_price_cache: TTLCache = TTLCache(maxsize=256, ttl=3600)


def _cache_key(tickers: tuple[str, ...], period: str) -> tuple:
    return hashkey(tuple(sorted(tickers)), period)


@cached(cache=_price_cache, key=lambda tickers, period: _cache_key(tickers, period))
def fetch_prices(tickers: tuple[str, ...], period: str = "3y") -> pd.DataFrame:
    """Download adjusted close prices for a set of tickers.

    Returns a DataFrame indexed by date, one column per ticker, forward-filled
    for occasional missing trading days and dropped where a ticker has no
    data at all (e.g. a bad symbol).
    """
    data = yf.download(
        list(tickers),
        period=period,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    if data.empty:
        raise ValueError(f"No price data found for: {', '.join(tickers)}")

    # yfinance returns a (ticker, field) MultiIndex for multi-ticker requests and,
    # depending on version, for single-ticker ones too — normalize both to a
    # plain ticker-per-column frame of closes.
    if isinstance(data.columns, pd.MultiIndex):
        available = data.columns.get_level_values(0).unique()
        prices = pd.DataFrame(
            {t: data[t]["Close"] for t in tickers if t in available and "Close" in data[t].columns}
        )
    else:
        prices = data["Close"].to_frame(name=tickers[0])

    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise ValueError(f"No price data found for: {', '.join(missing)}")

    # Crypto trades daily, equities do not. Forward-filling a stock across a
    # weekend invents flat days that depress its measured volatility and pull
    # correlations toward zero, so when the two are mixed, restrict everything to
    # the days the equities actually traded.
    equities = [t for t in prices.columns if not sectors.is_crypto(t)]
    if equities:
        trading_days = prices[equities].dropna(how="any").index
        prices = prices.loc[trading_days]

    return prices.ffill().dropna()


def fetch_returns(tickers: tuple[str, ...], period: str = "3y") -> pd.DataFrame:
    prices = fetch_prices(tickers, period)
    return prices.pct_change().dropna()


# Fixed watchlist for the header ticker strip: major US indices, vol, the
# 10-year yield, and bitcoin as a non-equity reference point. Short TTL since
# this is meant to feel live, unlike the hour-long cache above.
_PULSE_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("^GSPC", "S&P 500"),
    ("^IXIC", "Nasdaq"),
    ("^DJI", "Dow"),
    ("^VIX", "VIX"),
    ("^TNX", "10Y Yield"),
    ("BTC-USD", "Bitcoin"),
)
_pulse_cache: TTLCache = TTLCache(maxsize=1, ttl=60)


@cached(cache=_pulse_cache, key=lambda: hashkey("pulse"))
def fetch_market_pulse() -> list[dict]:
    """Last price and day-over-day % change for the header ticker strip."""
    symbols = tuple(s for s, _ in _PULSE_SYMBOLS)
    prices = fetch_prices(symbols, period="5d")
    out = []
    for symbol, label in _PULSE_SYMBOLS:
        if symbol not in prices.columns or len(prices[symbol]) < 2:
            continue
        series = prices[symbol].dropna()
        last, prev = float(series.iloc[-1]), float(series.iloc[-2])
        out.append(
            {
                "symbol": symbol,
                "label": label,
                "price": round(last, 2),
                "change_pct": round((last / prev - 1) * 100, 2) if prev else 0.0,
            }
        )
    return out


# Ticker metadata changes rarely, so cache it far longer than prices.
_meta_cache: TTLCache = TTLCache(maxsize=512, ttl=86400)


def _normalize_yield(raw) -> float | None:
    """Dividend yield as a percentage.

    yfinance (pinned at 1.6.0) already reports this as a percentage — AAPL comes
    back as 0.35 meaning 0.35%, not 35%. Older releases returned a fraction, so
    do not reintroduce a fraction-to-percent conversion without re-checking the
    installed version against a known yield. Values above 100% are treated as
    bad data rather than displayed.
    """
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0 or value > 100:
        return None
    return round(value, 2)


@cached(cache=_meta_cache, key=lambda ticker: hashkey(ticker))
def fetch_meta(ticker: str) -> dict:
    """Sector, long name, and dividend yield for one ticker.

    The static map is the primary source because Yahoo's `.info` endpoint is
    blocked from datacenter IPs — it works locally and returns nothing in
    production. `.info` is still consulted to cover symbols outside the map and
    to supply name and dividend yield, but every failure there degrades to empty
    fields rather than raising.
    """
    static_sector = sectors.lookup(ticker)

    info: dict[str, object] = {}
    try:
        fetched = yf.Ticker(ticker).info or {}
        if isinstance(fetched, dict):
            info = fetched
    except Exception:
        info = {}

    sector = static_sector or info.get("sector") or info.get("category")
    quote_type = info.get("quoteType")
    if not sector and isinstance(quote_type, str) and quote_type in {"ETF", "MUTUALFUND", "INDEX"}:
        sector = "Fund / Index"

    return {
        "ticker": ticker,
        "sector": sector,
        "name": info.get("longName") or info.get("shortName"),
        "dividend_yield": _normalize_yield(info.get("dividendYield")),
    }

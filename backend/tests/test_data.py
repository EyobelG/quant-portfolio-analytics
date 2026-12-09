"""Offline tests for the yfinance wrapper.

`yf.download` and `yf.Ticker` are stubbed. Nothing in this module should open
a socket, and the cache is cleared by the autouse fixture in conftest.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app import data


def _index(n: int = 4) -> pd.DatetimeIndex:
    return pd.bdate_range("2024-01-02", periods=n)


def _multi(tickers: list[str], closes: dict[str, list[float]]) -> pd.DataFrame:
    idx = _index(len(next(iter(closes.values()))))
    columns = pd.MultiIndex.from_tuples([(t, "Open") for t in tickers] + [(t, "Close") for t in tickers])
    frame = pd.DataFrame(index=idx, columns=columns, dtype=float)
    for ticker in tickers:
        frame[(ticker, "Open")] = closes[ticker]
        frame[(ticker, "Close")] = closes[ticker]
    return frame


class TestFetchPrices:
    def test_multi_ticker_frame_keeps_closes_only(self, monkeypatch):
        downloaded = _multi(["AAA", "BBB"], {"AAA": [10, 11, 12, 13], "BBB": [20, 21, 22, 23]})
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)

        prices = data.fetch_prices(("AAA", "BBB"), "1y")

        assert list(prices.columns) == ["AAA", "BBB"]
        assert prices["AAA"].iloc[-1] == pytest.approx(13)

    def test_single_ticker_flat_columns(self, monkeypatch):
        idx = _index(3)
        downloaded = pd.DataFrame({"Open": [1, 2, 3], "Close": [4, 5, 6]}, index=idx)
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)

        prices = data.fetch_prices(("AAA",), "1y")

        assert list(prices.columns) == ["AAA"]
        assert prices["AAA"].tolist() == [4, 5, 6]

    def test_empty_download_raises(self, monkeypatch):
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: pd.DataFrame())
        with pytest.raises(ValueError, match="No price data"):
            data.fetch_prices(("AAA",), "1y")

    def test_missing_ticker_raises(self, monkeypatch):
        downloaded = _multi(["AAA"], {"AAA": [1, 2, 3, 4]})
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)
        with pytest.raises(ValueError, match="BBB"):
            data.fetch_prices(("AAA", "BBB"), "1y")

    def test_all_nan_column_is_missing(self, monkeypatch):
        downloaded = _multi(["AAA"], {"AAA": [np.nan, np.nan, np.nan, np.nan]})
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)
        with pytest.raises(ValueError, match="AAA"):
            data.fetch_prices(("AAA",), "1y")

    def test_equity_gap_day_is_dropped_not_filled(self, monkeypatch):
        # Filling a missing equity session would invent a flat day and bias vol.
        idx = _index(3)
        columns = pd.MultiIndex.from_tuples([("AAA", "Close")])
        downloaded = pd.DataFrame({("AAA", "Close"): [10.0, np.nan, 12.0]}, index=idx, columns=columns)
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)

        prices = data.fetch_prices(("AAA",), "1y")

        assert prices["AAA"].tolist() == [10.0, 12.0]

    def test_crypto_gap_is_forward_filled(self, monkeypatch):
        idx = pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07"])
        columns = pd.MultiIndex.from_tuples([("BTC-USD", "Close")])
        downloaded = pd.DataFrame(
            {("BTC-USD", "Close"): [10.0, np.nan, 12.0]}, index=idx, columns=columns
        )
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)

        prices = data.fetch_prices(("BTC-USD",), "1y")

        assert prices["BTC-USD"].tolist() == [10.0, 10.0, 12.0]

    def test_mixed_crypto_drops_equity_weekends(self, monkeypatch):
        idx = pd.to_datetime(["2024-01-05", "2024-01-06", "2024-01-07", "2024-01-08"])
        columns = pd.MultiIndex.from_tuples([("AAPL", "Close"), ("BTC-USD", "Close")])
        downloaded = pd.DataFrame(
            {
                ("AAPL", "Close"): [100.0, np.nan, np.nan, 110.0],
                ("BTC-USD", "Close"): [40.0, 41.0, 42.0, 43.0],
            },
            index=idx,
            columns=columns,
        )
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)

        prices = data.fetch_prices(("AAPL", "BTC-USD"), "1y")

        assert list(prices.index) == [idx[0], idx[-1]]
        assert prices["BTC-USD"].tolist() == [40.0, 43.0]

    def test_repeat_call_uses_the_cache(self, monkeypatch):
        calls = {"n": 0}
        downloaded = _multi(["AAA"], {"AAA": [1, 2, 3, 4]})

        def download(*args, **kwargs):
            calls["n"] += 1
            return downloaded

        monkeypatch.setattr(data.yf, "download", download)
        first = data.fetch_prices(("AAA",), "2y")
        second = data.fetch_prices(("AAA",), "2y")

        assert calls["n"] == 1
        assert second.equals(first)


class TestFetchReturns:
    def test_returns_are_pct_change(self, monkeypatch):
        idx = _index(3)
        downloaded = pd.DataFrame({"Close": [100.0, 110.0, 121.0]}, index=idx)
        monkeypatch.setattr(data.yf, "download", lambda *a, **k: downloaded)

        returns = data.fetch_returns(("AAA",), "1y")

        assert returns["AAA"].tolist() == pytest.approx([0.1, 0.1])


class TestNormalizeYield:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, None),
            ("nope", None),
            (0, None),
            (-1, None),
            (101, None),
            (0.35, 0.35),
            ("1.5", 1.5),
        ],
    )
    def test_bounds(self, raw, expected):
        assert data._normalize_yield(raw) == expected


class TestFetchMeta:
    def test_static_sector_survives_info_failure(self, monkeypatch):
        class Boom:
            def __init__(self, ticker):
                pass

            @property
            def info(self):
                raise RuntimeError("yahoo blocked")

        monkeypatch.setattr(data.yf, "Ticker", Boom)
        meta = data.fetch_meta("AAPL")
        assert meta["ticker"] == "AAPL"
        assert meta["sector"] == "Technology"
        assert meta["name"] is None
        assert meta["dividend_yield"] is None

    def test_unknown_etf_uses_quote_type_and_yield(self, monkeypatch):
        class Ticker:
            def __init__(self, ticker):
                self.info = {
                    "quoteType": "ETF",
                    "longName": "Example Fund",
                    "dividendYield": 1.25,
                }

        monkeypatch.setattr(data.yf, "Ticker", Ticker)
        meta = data.fetch_meta("ZZZETF")
        assert meta["sector"] == "Fund / Index"
        assert meta["name"] == "Example Fund"
        assert meta["dividend_yield"] == 1.25

    def test_info_sector_fills_a_gap_in_the_static_map(self, monkeypatch):
        class Ticker:
            def __init__(self, ticker):
                self.info = {"sector": "Energy", "shortName": "Drill Co", "dividendYield": 0}

        monkeypatch.setattr(data.yf, "Ticker", Ticker)
        meta = data.fetch_meta("DRILL")
        assert meta["sector"] == "Energy"
        assert meta["name"] == "Drill Co"
        assert meta["dividend_yield"] is None

    def test_meta_is_cached(self, monkeypatch):
        calls = {"n": 0}

        class Ticker:
            def __init__(self, ticker):
                calls["n"] += 1
                self.info = {"longName": "Apple"}

        monkeypatch.setattr(data.yf, "Ticker", Ticker)
        data.fetch_meta("AAPL")
        data.fetch_meta("AAPL")
        assert calls["n"] == 1

"""Shared fixtures.

Numeric tests never touch the network. API tests add their own stubs. This
file only keeps process-wide state from leaking between tests: price caches,
and the in-process rate limiter once the app has been imported.
"""

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail fast if a test reaches Yahoo. Individual tests stub the client they need."""

    def boom(*args, **kwargs):
        raise AssertionError("test reached yfinance; stub the call instead")

    monkeypatch.setattr("yfinance.download", boom)
    monkeypatch.setattr("yfinance.Ticker", boom)


@pytest.fixture(autouse=True)
def _clear_price_caches():
    from app.blacklitterman import _shares_cache
    from app.data import _meta_cache, _price_cache

    _price_cache.clear()
    _meta_cache.clear()
    _shares_cache.clear()
    yield
    _price_cache.clear()
    _meta_cache.clear()
    _shares_cache.clear()


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    main = sys.modules.get("app.main")
    app = getattr(main, "app", None)
    limiter = getattr(getattr(app, "state", None), "limiter", None)
    if limiter is not None:
        limiter.reset()
    yield
    if limiter is not None:
        limiter.reset()

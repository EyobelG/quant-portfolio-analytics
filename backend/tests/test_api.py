"""HTTP contract tests.

External calls (yfinance, Alpaca, the advisor proxy) are stubbed. The suite
must stay deterministic with no network and no API keys.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import broker
from app.broker import OrderResult
from app.main import _resolve_holdings, app
from app.schemas import Holding, PortfolioRequest


def _frame(tickers: tuple[str, ...], n: int) -> pd.DataFrame:
    idx = pd.bdate_range("2021-01-04", periods=n)
    seed = sum(ord(ch) for ticker in tickers for ch in ticker) % (2**31)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.01, size=(n, len(tickers)))
    levels = 100.0 * np.cumprod(1.0 + rets, axis=0)
    return pd.DataFrame(levels, index=idx, columns=list(tickers))


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def market(monkeypatch):
    """Stub every upstream the routes can reach. `install(n=...)` rebuilds prices."""

    def install(n: int = 260) -> None:
        def fetch_prices(tickers, period="3y"):
            return _frame(tuple(tickers), n)

        def fetch_returns(tickers, period="3y"):
            return fetch_prices(tickers, period).pct_change().dropna()

        def fetch_meta(ticker):
            return {
                "ticker": ticker,
                "sector": "Technology",
                "name": f"{ticker} Inc",
                "dividend_yield": 0.4,
            }

        monkeypatch.setattr("app.main.fetch_prices", fetch_prices)
        monkeypatch.setattr("app.main.fetch_returns", fetch_returns)
        monkeypatch.setattr("app.main.fetch_meta", fetch_meta)
        monkeypatch.setattr("app.advanced.fetch_shares_outstanding", lambda ticker: 1_000_000_000.0)
        monkeypatch.setattr(
            "app.blacklitterman.fetch_shares_outstanding", lambda ticker: 1_000_000_000.0
        )

        def no_factors(period="3y"):
            raise ValueError("factor download disabled in tests")

        monkeypatch.setattr("app.factors.fetch_factor_returns", no_factors)

    def boom(*args, **kwargs):
        raise AssertionError("test reached yfinance; stub the call instead")

    monkeypatch.setattr("yfinance.download", boom)
    monkeypatch.setattr("yfinance.Ticker", boom)
    install()
    return install


def _portfolio(weights: dict[str, float] | None = None, period: str = "3y", **extra) -> dict:
    weights = weights or {"AAPL": 0.6, "MSFT": 0.4}
    body = {
        "holdings": [{"ticker": ticker, "weight": weight} for ticker, weight in weights.items()],
        "period": period,
        "benchmark": "^GSPC",
    }
    body.update(extra)
    return body


def _token(monkeypatch, token: str = "test-token") -> dict[str, str]:
    monkeypatch.setenv("BROKER_API_TOKEN", token)
    return {"Authorization": f"Bearer {token}"}


def _account() -> dict:
    return {
        "equity": 100_000.0,
        "cash": 25_000.0,
        "buying_power": 50_000.0,
        "portfolio_value": 100_000.0,
    }


class TestHealth:
    def test_health(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestAnalyze:
    def test_happy_path(self, client, market):
        response = client.post("/api/analyze", json=_portfolio())
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["calendar"]["periods_per_year"] == 252
        assert body["calendar"]["has_crypto"] is False
        for key in (
            "annual_return",
            "annual_volatility",
            "sharpe_ratio",
            "sortino_ratio",
            "max_drawdown",
            "var_95",
            "cvar_95",
            "beta",
            "alpha",
        ):
            assert key in body["metrics"]
        assert body["optimization"]["frontier"]
        assert set(body["optimization"]["max_sharpe_weights"]) == {"AAPL", "MSFT"}
        assert body["backtest"]["dates"]
        assert body["composition"]["available"] is True
        assert body["composition"]["sector_weights"]["Technology"] == pytest.approx(1.0)
        assert body["drawdown"]["drawdown"]
        assert body["distribution"]["counts"]

    def test_public_without_credentials(self, client, market):
        response = client.post("/api/analyze", json=_portfolio())
        assert response.status_code == 200

    def test_crypto_calendar(self, client, market):
        response = client.post(
            "/api/analyze",
            json=_portfolio({"BTC-USD": 0.5, "ETH-USD": 0.5}),
        )
        assert response.status_code == 200, response.text
        calendar = response.json()["calendar"]
        assert calendar["periods_per_year"] == 365
        assert calendar["has_crypto"] is True
        assert calendar["mixed"] is False

    def test_mixed_crypto_and_equity(self, client, market):
        response = client.post(
            "/api/analyze",
            json=_portfolio({"AAPL": 0.5, "BTC-USD": 0.5}),
        )
        assert response.status_code == 200, response.text
        assert response.json()["calendar"]["mixed"] is True

    def test_weights_must_sum_to_one(self, client):
        response = client.post("/api/analyze", json=_portfolio({"AAPL": 0.2, "MSFT": 0.2}))
        assert response.status_code == 422
        assert "sum to 1.0" in response.json()["detail"]

    def test_duplicate_tickers(self, client):
        response = client.post(
            "/api/analyze",
            json={
                "holdings": [
                    {"ticker": "AAPL", "weight": 0.5},
                    {"ticker": "aapl", "weight": 0.5},
                ]
            },
        )
        assert response.status_code == 422
        assert "Duplicate ticker" in response.json()["detail"]

    def test_blank_ticker_is_rejected_before_the_sum_check(self):
        request = PortfolioRequest.model_construct(
            holdings=[Holding.model_construct(ticker="   ", weight=1.0)],
            benchmark="^GSPC",
            period="3y",
        )
        with pytest.raises(Exception) as exc:
            _resolve_holdings(request)
        assert exc.value.status_code == 422
        assert "blank" in exc.value.detail

    def test_too_many_holdings(self, client):
        holdings = [{"ticker": f"T{i:02d}", "weight": 1 / 26} for i in range(26)]
        response = client.post("/api/analyze", json={"holdings": holdings})
        assert response.status_code == 422

    def test_negative_weight_and_bad_period_and_bad_ticker(self, client):
        assert client.post("/api/analyze", json=_portfolio({"AAPL": -0.1, "MSFT": 1.1})).status_code == 422
        assert client.post("/api/analyze", json=_portfolio(period="1d")).status_code == 422
        assert (
            client.post(
                "/api/analyze",
                json={"holdings": [{"ticker": "bad ticker", "weight": 1}]},
            ).status_code
            == 422
        )

    def test_upstream_price_error_is_422(self, client, market, monkeypatch):
        def fail(tickers, period="3y"):
            raise ValueError("No price data found for: NOPE")

        monkeypatch.setattr("app.main.fetch_prices", fail)
        response = client.post("/api/analyze", json=_portfolio())
        assert response.status_code == 422
        assert "NOPE" in response.json()["detail"]

    def test_metadata_failure_does_not_fail_the_analysis(self, client, market, monkeypatch):
        def fail(ticker):
            raise RuntimeError("info endpoint down")

        monkeypatch.setattr("app.main.fetch_meta", fail)
        response = client.post("/api/analyze", json=_portfolio())
        assert response.status_code == 200, response.text
        composition = response.json()["composition"]
        assert composition["available"] is False
        assert composition["holdings"] == []


class TestAdvanced:
    def test_short_history_degrades_blocks_instead_of_500(self, client, market):
        market(n=80)
        response = client.post("/api/advanced", json=_portfolio())
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["walk_forward"]["available"] is False
        assert "reason" in body["walk_forward"]
        assert body["factors"]["available"] is False
        assert "factor download disabled" in body["factors"]["reason"]
        # A block that can still run must not be taken down by the others.
        assert body["inference"]["available"] is True
        assert body["risk_structure"]["available"] is True

    def test_price_error_is_422(self, client, market, monkeypatch):
        monkeypatch.setattr(
            "app.main.fetch_prices",
            lambda tickers, period="3y": (_ for _ in ()).throw(ValueError("missing")),
        )
        response = client.post("/api/advanced", json=_portfolio())
        assert response.status_code == 422
        assert response.json()["detail"] == "missing"


class TestBlackLitterman:
    def test_no_views(self, client, market):
        response = client.post("/api/black-litterman", json=_portfolio())
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["tickers"] == ["AAPL", "MSFT"]
        assert body["views"] == []
        assert body["market_caps_available"] is True
        assert sum(body["market_weights"]) == pytest.approx(1.0)

    def test_needs_two_holdings(self, client, market):
        response = client.post("/api/black-litterman", json=_portfolio({"AAPL": 1.0}))
        assert response.status_code == 422
        assert "two holdings" in response.json()["detail"]

    def test_view_must_name_a_held_ticker(self, client, market):
        response = client.post(
            "/api/black-litterman",
            json=_portfolio(
                views=[{"type": "absolute", "asset": "TSLA", "value": 0.1, "confidence": 0.5}]
            ),
        )
        assert response.status_code == 422

    def test_price_error_is_422(self, client, market, monkeypatch):
        monkeypatch.setattr(
            "app.main.fetch_prices",
            lambda tickers, period="3y": (_ for _ in ()).throw(ValueError("missing")),
        )
        response = client.post("/api/black-litterman", json=_portfolio())
        assert response.status_code == 422
        assert response.json()["detail"] == "missing"

    def test_solver_failure_is_422(self, client, market, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError("singular covariance")

        monkeypatch.setattr("app.main.run_black_litterman", boom)
        response = client.post("/api/black-litterman", json=_portfolio())
        assert response.status_code == 422
        assert "singular covariance" in response.json()["detail"]

    def test_relative_view_needs_a_counterpart(self, client, market):
        response = client.post(
            "/api/black-litterman",
            json=_portfolio(
                views=[{"type": "relative", "asset": "AAPL", "value": 0.02, "confidence": 0.5}]
            ),
        )
        assert response.status_code == 422

    def test_relative_view_rejects_an_unknown_or_identical_counterpart(self, client, market):
        unknown = client.post(
            "/api/black-litterman",
            json=_portfolio(
                views=[
                    {
                        "type": "relative",
                        "asset": "AAPL",
                        "versus": "TSLA",
                        "value": 0.02,
                        "confidence": 0.5,
                    }
                ]
            ),
        )
        same = client.post(
            "/api/black-litterman",
            json=_portfolio(
                views=[
                    {
                        "type": "relative",
                        "asset": "AAPL",
                        "versus": "AAPL",
                        "value": 0.02,
                        "confidence": 0.5,
                    }
                ]
            ),
        )
        assert unknown.status_code == 422
        assert same.status_code == 422

    def test_absolute_view_is_applied(self, client, market):
        response = client.post(
            "/api/black-litterman",
            json=_portfolio(
                views=[{"type": "absolute", "asset": "aapl", "value": 0.12, "confidence": 0.8}]
            ),
        )
        assert response.status_code == 200, response.text
        view = response.json()["views"][0]
        assert view["asset"] == "AAPL"
        assert view["versus"] is None
        assert view["confidence"] == pytest.approx(0.8)


class TestTickerMetrics:
    def test_returns_builder_payload(self, client, monkeypatch):
        seen = {}

        def build(ticker, period="3y"):
            seen["ticker"] = ticker
            seen["period"] = period
            return {"ticker": ticker, "period": period, "last_price": 10}

        monkeypatch.setattr("app.main.build_ticker_metrics", build)
        response = client.get("/api/ticker/aapl/metrics", params={"period": "1y"})
        assert response.status_code == 200
        assert response.json()["ticker"] == "aapl"
        assert seen == {"ticker": "aapl", "period": "1y"}

    def test_value_error_is_422(self, client, monkeypatch):
        def build(ticker, period="3y"):
            raise ValueError("No price data found for: NOPE")

        monkeypatch.setattr("app.main.build_ticker_metrics", build)
        response = client.get("/api/ticker/NOPE/metrics")
        assert response.status_code == 422
        assert "NOPE" in response.json()["detail"]


class TestAdvisor:
    def test_validation(self, client):
        assert client.post("/api/advisor/session", json={"user_id": ""}).status_code == 422
        assert (
            client.post(
                "/api/advisor/chat",
                json={"user_id": "u", "session_id": "s", "message": ""},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/advisor/chat",
                json={"user_id": "u", "session_id": "s", "message": "x" * 4001},
            ).status_code
            == 422
        )

    def test_session_is_proxied(self, client, monkeypatch):
        import app.advisor as advisor

        class Response:
            status_code = 200
            text = ""

            def json(self):
                return {"id": "sess-1"}

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None):
                assert url.endswith("/users/user-1/sessions")
                return Response()

        monkeypatch.setattr(advisor.httpx, "AsyncClient", Client)
        response = client.post("/api/advisor/session", json={"user_id": "user-1"})
        assert response.status_code == 200
        assert response.json() == {"id": "sess-1"}

    def test_session_unreachable_is_502(self, client, monkeypatch):
        import httpx

        import app.advisor as advisor

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None):
                raise httpx.ConnectError("down")

        monkeypatch.setattr(advisor.httpx, "AsyncClient", Client)
        response = client.post("/api/advisor/session", json={"user_id": "user-1"})
        assert response.status_code == 502
        assert "unreachable" in response.json()["detail"]

    def test_chat_streams_and_surfaces_proxy_errors(self, client, monkeypatch):
        import httpx

        import app.advisor as advisor

        class StreamResponse:
            status_code = 200

            async def aiter_bytes(self):
                yield b"data: hello\n\n"

            async def aread(self):
                return b""

        class Stream:
            async def __aenter__(self):
                return StreamResponse()

            async def __aexit__(self, *exc):
                return False

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def stream(self, method, url, json=None):
                return Stream()

        monkeypatch.setattr(advisor.httpx, "AsyncClient", Client)
        ok = client.post(
            "/api/advisor/chat",
            json={"user_id": "u", "session_id": "s", "message": "hi"},
        )
        assert ok.status_code == 200
        assert b"hello" in ok.content

        class Down:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def stream(self, method, url, json=None):
                raise httpx.ConnectError("down")

        monkeypatch.setattr(advisor.httpx, "AsyncClient", Down)
        failed = client.post(
            "/api/advisor/chat",
            json={"user_id": "u", "session_id": "s", "message": "hi"},
        )
        assert failed.status_code == 200
        assert b"unreachable" in failed.content


class TestBroker:
    def test_account_positions_orders_and_submit_round_trip(self, client, monkeypatch):
        headers = _token(monkeypatch)
        monkeypatch.setattr(broker, "get_account", _account)
        monkeypatch.setattr(
            broker, "get_positions", lambda: {"AAPL": {"qty": 1.0, "market_value": 10.0}}
        )
        monkeypatch.setattr(
            broker,
            "get_recent_orders",
            lambda limit=20: [
                {
                    "id": "ord-1",
                    "symbol": "AAPL",
                    "side": "buy",
                    "notional": 10.0,
                    "qty": None,
                    "status": "filled",
                    "submitted_at": None,
                    "filled_at": None,
                }
            ],
        )
        captured: dict = {}

        def submit(orders):
            captured["orders"] = list(orders)
            return [
                OrderResult(
                    ticker=orders[0].ticker,
                    side=orders[0].side,
                    notional=orders[0].notional,
                    status="accepted",
                    order_id="ord-9",
                )
            ]

        monkeypatch.setattr(broker, "submit_orders", submit)

        account = client.get("/api/broker/account", headers=headers)
        assert account.status_code == 200
        assert account.json()["equity"] == 100_000.0

        positions = client.get("/api/broker/positions", headers=headers)
        assert positions.status_code == 200
        assert "AAPL" in positions.json()

        orders = client.get("/api/broker/orders", headers=headers)
        assert orders.status_code == 200
        assert orders.json()["orders"][0]["id"] == "ord-1"

        submitted = client.post(
            "/api/broker/rebalance/submit",
            headers=headers,
            json={"orders": [{"ticker": "MSFT", "side": "buy", "notional": 12.5}]},
        )
        assert submitted.status_code == 200, submitted.text
        assert captured["orders"][0].ticker == "MSFT"
        assert captured["orders"][0].notional == pytest.approx(12.5)
        assert submitted.json()["results"][0]["status"] == "accepted"

    def test_preview_uses_the_confirmed_order_shape(self, client, market, monkeypatch):
        headers = _token(monkeypatch)
        monkeypatch.setattr(broker, "get_account", _account)
        monkeypatch.setattr(broker, "get_positions", lambda: {})
        monkeypatch.setattr(
            "app.main.select_best_strategy",
            lambda *a, **k: {
                "key": "equal_weight",
                "label": "Equal weight",
                "sharpe_ratio": 0.42,
                "weights": {"AAPL": 0.5, "MSFT": 0.5},
            },
        )
        response = client.post(
            "/api/broker/rebalance/preview",
            headers=headers,
            json=_portfolio(),
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["strategy"] == "equal_weight"
        assert {order["ticker"] for order in body["orders"]} == {"AAPL", "MSFT"}
        assert all(order["side"] == "buy" for order in body["orders"])
        assert sum(order["notional"] for order in body["orders"]) == pytest.approx(100_000.0)

    def test_preview_price_and_strategy_errors_are_422(self, client, market, monkeypatch):
        headers = _token(monkeypatch)

        def fail(tickers, period="3y"):
            raise ValueError("no prices")

        monkeypatch.setattr("app.main.fetch_prices", fail)
        prices = client.post(
            "/api/broker/rebalance/preview", headers=headers, json=_portfolio()
        )
        assert prices.status_code == 422
        assert prices.json()["detail"] == "no prices"

        monkeypatch.setattr("app.main.fetch_prices", lambda tickers, period="3y": _frame(tuple(tickers), 80))
        monkeypatch.setattr(
            "app.main.fetch_returns",
            lambda tickers, period="3y": _frame(tuple(tickers), 80).pct_change().dropna(),
        )

        def no_strategy(*args, **kwargs):
            raise ValueError("not enough history")

        monkeypatch.setattr("app.main.select_best_strategy", no_strategy)
        strategy = client.post(
            "/api/broker/rebalance/preview", headers=headers, json=_portfolio()
        )
        assert strategy.status_code == 422
        assert strategy.json()["detail"] == "not enough history"

    def test_preview_needs_two_holdings(self, client, monkeypatch):
        headers = _token(monkeypatch)
        response = client.post(
            "/api/broker/rebalance/preview",
            headers=headers,
            json=_portfolio({"AAPL": 1.0}),
        )
        assert response.status_code == 422

    def test_missing_alpaca_keys_are_503(self, client, monkeypatch):
        headers = _token(monkeypatch)

        def unconfigured():
            raise broker.BrokerNotConfigured("ALPACA_API_KEY / ALPACA_SECRET_KEY are not configured")

        monkeypatch.setattr(broker, "get_account", unconfigured)
        response = client.get("/api/broker/account", headers=headers)
        assert response.status_code == 503
        assert "ALPACA_API_KEY" in response.json()["detail"]

    def test_alpaca_failure_is_502(self, client, monkeypatch):
        headers = _token(monkeypatch)

        def blow_up():
            raise RuntimeError("alpaca 500")

        monkeypatch.setattr(broker, "get_account", blow_up)
        response = client.get("/api/broker/account", headers=headers)
        assert response.status_code == 502
        assert "alpaca 500" in response.json()["detail"]

    def test_submit_rejects_empty_and_invalid_orders(self, client, monkeypatch):
        headers = _token(monkeypatch)
        assert (
            client.post("/api/broker/rebalance/submit", headers=headers, json={"orders": []}).status_code
            == 422
        )
        assert (
            client.post(
                "/api/broker/rebalance/submit",
                headers=headers,
                json={"orders": [{"ticker": "AAPL", "side": "hold", "notional": 10}]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/broker/rebalance/submit",
                headers=headers,
                json={"orders": [{"ticker": "AAPL", "side": "buy", "notional": 0}]},
            ).status_code
            == 422
        )

    def test_account_requires_bearer_token(self, client, monkeypatch):
        monkeypatch.setenv("BROKER_API_TOKEN", "test-token")
        monkeypatch.setattr(broker, "get_account", _account)
        missing = client.get("/api/broker/account")
        assert missing.status_code == 401
        wrong = client.get("/api/broker/account", headers={"Authorization": "Bearer nope"})
        assert wrong.status_code == 403
        assert "nope" not in wrong.text

    def test_routes_fail_closed_when_server_token_is_unset(self, client, monkeypatch):
        monkeypatch.delenv("BROKER_API_TOKEN", raising=False)
        monkeypatch.setattr(broker, "get_account", _account)
        anonymous = client.get("/api/broker/account")
        presented = client.get("/api/broker/account", headers={"Authorization": "Bearer anything"})
        assert anonymous.status_code == 503
        assert presented.status_code == 503
        assert "equity" not in anonymous.text

    def test_every_broker_route_rejects_anonymous_callers(self, client, monkeypatch):
        monkeypatch.setenv("BROKER_API_TOKEN", "test-token")
        monkeypatch.setattr(broker, "get_account", _account)
        monkeypatch.setattr(broker, "get_positions", lambda: {})
        monkeypatch.setattr(broker, "get_recent_orders", lambda limit=20: [])
        checks = [
            client.get("/api/broker/account"),
            client.get("/api/broker/positions"),
            client.get("/api/broker/orders"),
            client.post("/api/broker/rebalance/preview", json=_portfolio()),
            client.post(
                "/api/broker/rebalance/submit",
                json={"orders": [{"ticker": "AAPL", "side": "buy", "notional": 10}]},
            ),
        ]
        assert [response.status_code for response in checks] == [401, 401, 401, 401, 401]


class TestRateLimit:
    def test_broker_limit_and_per_ip_buckets(self, client, monkeypatch):
        monkeypatch.setenv("BROKER_API_TOKEN", "test-token")
        monkeypatch.setenv("RATE_LIMIT_BROKER", "2/60")
        monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
        app.state.limiter.reset()
        monkeypatch.setattr(broker, "get_account", _account)
        headers = {"Authorization": "Bearer test-token"}

        assert client.get("/api/broker/account", headers=headers).status_code == 200
        assert client.get("/api/broker/account", headers=headers).status_code == 200
        blocked = client.get("/api/broker/account", headers=headers)
        assert blocked.status_code == 429
        assert int(blocked.headers["retry-after"]) >= 1

        other = client.get(
            "/api/broker/account",
            headers={**headers, "X-Forwarded-For": "203.0.113.8"},
        )
        assert other.status_code == 200

    def test_forwarded_for_does_not_bypass_the_limit_without_trusted_hops(self, client, monkeypatch):
        monkeypatch.setenv("BROKER_API_TOKEN", "test-token")
        monkeypatch.setenv("RATE_LIMIT_BROKER", "1/60")
        monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
        app.state.limiter.reset()
        monkeypatch.setattr(broker, "get_account", _account)
        headers = {"Authorization": "Bearer test-token"}
        assert client.get("/api/broker/account", headers=headers).status_code == 200
        spoofed = client.get(
            "/api/broker/account",
            headers={**headers, "X-Forwarded-For": "203.0.113.50"},
        )
        assert spoofed.status_code == 429

    def test_anonymous_broker_calls_count_toward_the_limit(self, client, monkeypatch):
        monkeypatch.setenv("BROKER_API_TOKEN", "test-token")
        monkeypatch.setenv("RATE_LIMIT_BROKER", "2/60")
        app.state.limiter.reset()
        first = client.get("/api/broker/account")
        second = client.get("/api/broker/account")
        third = client.get("/api/broker/account")
        assert first.status_code == 401
        assert second.status_code == 401
        assert third.status_code == 429

    def test_compute_routes_are_limited_and_health_is_not(self, client, market, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_COMPUTE", "2/60")
        app.state.limiter.reset()
        body = _portfolio()
        assert client.post("/api/analyze", json=body).status_code == 200
        assert client.post("/api/analyze", json=body).status_code == 200
        blocked = client.post("/api/analyze", json=body)
        assert blocked.status_code == 429

        for _ in range(5):
            assert client.get("/health").status_code == 200

    def test_ticker_lookups_do_not_share_the_compute_budget(self, client, market, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_COMPUTE", "1/60")
        monkeypatch.setenv("RATE_LIMIT_TICKER", "2/60")
        app.state.limiter.reset()

        def build(ticker, period="3y"):
            return {"ticker": ticker}

        monkeypatch.setattr("app.main.build_ticker_metrics", build)
        assert client.post("/api/analyze", json=_portfolio()).status_code == 200
        assert client.post("/api/analyze", json=_portfolio()).status_code == 429
        assert client.get("/api/ticker/AAPL/metrics").status_code == 200
        assert client.get("/api/ticker/MSFT/metrics").status_code == 200
        assert client.get("/api/ticker/JPM/metrics").status_code == 429

    def test_advisor_is_limited(self, client, monkeypatch):
        import app.advisor as advisor

        monkeypatch.setenv("RATE_LIMIT_ADVISOR", "1/60")
        app.state.limiter.reset()

        class Response:
            status_code = 200
            text = ""

            def json(self):
                return {"id": "sess-1"}

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, json=None):
                return Response()

        monkeypatch.setattr(advisor.httpx, "AsyncClient", Client)
        assert client.post("/api/advisor/session", json={"user_id": "u"}).status_code == 200
        assert client.post("/api/advisor/session", json={"user_id": "u"}).status_code == 429


class TestCORS:
    def test_default_allows_local_dev_only(self, client, monkeypatch):
        monkeypatch.delenv("CORS_ORIGINS", raising=False)
        allowed = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"

        blocked = client.get("/health", headers={"Origin": "https://evil.example"})
        assert blocked.status_code == 200
        assert blocked.headers.get("access-control-allow-origin") is None

        preflight = client.options(
            "/api/analyze",
            headers={
                "Origin": "http://127.0.0.1:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert preflight.status_code == 200
        allow_headers = preflight.headers["access-control-allow-headers"].lower()
        assert "authorization" in allow_headers
        assert "content-type" in allow_headers

    def test_env_replaces_the_default_origins(self, client, monkeypatch):
        monkeypatch.setenv(
            "CORS_ORIGINS",
            "https://quant-portfolio-web.onrender.com, https://portfolio.example",
        )
        ok = client.get(
            "/health",
            headers={"Origin": "https://portfolio.example"},
        )
        assert ok.headers["access-control-allow-origin"] == "https://portfolio.example"

        local = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert local.headers.get("access-control-allow-origin") is None

        denied = client.options(
            "/api/analyze",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert denied.status_code == 400

    def test_requests_without_an_origin_still_work(self, client, market):
        # Server-side callers (the Go agent, curl) do not send Origin.
        assert client.get("/health").status_code == 200
        assert client.post("/api/analyze", json=_portfolio()).status_code == 200

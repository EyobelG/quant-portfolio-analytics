"""Unit tests for the in-process limiter. HTTP coverage lives in test_api.py."""

from starlette.requests import Request

from app.limits import RateLimiter, budget, client_ip


def test_window_expires_and_reports_retry_after(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_BROKER", "1/10")
    limiter = RateLimiter()
    assert limiter.hit("broker", "203.0.113.4", now=0.0) is None
    assert limiter.hit("broker", "203.0.113.4", now=1.0) == 9
    assert limiter.hit("broker", "203.0.113.4", now=10.0) is None


def test_scopes_do_not_share_a_bucket(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_BROKER", "1/60")
    monkeypatch.setenv("RATE_LIMIT_COMPUTE", "1/60")
    limiter = RateLimiter()
    assert limiter.hit("broker", "a", now=0.0) is None
    assert limiter.hit("compute", "a", now=0.0) is None
    assert limiter.hit("broker", "a", now=1.0) is not None


def test_zero_capacity_disables_the_scope(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_COMPUTE", "0/60")
    limiter = RateLimiter()
    assert limiter.hit("compute", "a", now=0.0) is None
    assert limiter.hit("compute", "a", now=0.0) is None


def test_unparsable_budget_keeps_the_default(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_BROKER", "lots")
    assert budget("broker") == (30, 60.0)
    monkeypatch.setenv("RATE_LIMIT_BROKER", "-1/60")
    assert budget("broker") == (30, 60.0)


def test_unknown_scope_has_a_fallback_budget(monkeypatch):
    monkeypatch.delenv("RATE_LIMIT_OTHER", raising=False)
    assert budget("other") == (60, 60.0)


def test_client_ip_prefers_the_forwarded_header_and_falls_back():
    forwarded = Request(
        {
            "type": "http",
            "headers": [(b"x-forwarded-for", b"203.0.113.9, 10.0.0.1")],
            "client": ("127.0.0.1", 1234),
        }
    )
    assert client_ip(forwarded) == "203.0.113.9"

    direct = Request({"type": "http", "headers": [], "client": ("192.0.2.4", 9)})
    assert client_ip(direct) == "192.0.2.4"

    missing = Request({"type": "http", "headers": []})
    assert client_ip(missing) == "unknown"

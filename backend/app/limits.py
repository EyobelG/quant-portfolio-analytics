"""Fixed-window rate limits, keyed by route scope and client IP.

In-process on purpose. Render's free tier runs one worker, and a shared store
would be a new service for a limit that only has to slow a single paper
account and a handful of heavy analytics calls. Several workers would each
keep their own window.

Budgets come from ``RATE_LIMIT_<SCOPE>`` as ``COUNT/SECONDS`` (for example
``30/60``). ``0/60`` turns that scope off. An unparsable value keeps the
default rather than failing the request.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException, Request

# Requests per window. Compute covers analyze, advanced, and Black-Litterman.
# Ticker snapshots have their own budget: the Go advisor calls that route from
# one service IP, and it must not spend the interactive compute quota.
# Broker is tighter because those routes can read the account and submit orders.
_DEFAULTS: dict[str, tuple[int, float]] = {
    "broker": (30, 60.0),
    "compute": (20, 60.0),
    "ticker": (60, 60.0),
    "advisor": (20, 60.0),
}


@dataclass
class _Window:
    start: float
    count: int
    window: float


class RateLimiter:
    def __init__(self) -> None:
        self._windows: dict[tuple[str, str], _Window] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._windows.clear()

    def hit(self, scope: str, client: str, now: float | None = None) -> int | None:
        """Return None when the call is allowed, or a Retry-After delay in seconds."""
        capacity, window = budget(scope)
        if capacity <= 0 or window <= 0:
            return None
        moment = time.monotonic() if now is None else now
        key = (scope, client)
        with self._lock:
            # Drop every expired window, including clients who never come back.
            stale = [
                seen
                for seen, slot in self._windows.items()
                if moment - slot.start >= slot.window
            ]
            for seen in stale:
                del self._windows[seen]
            slot = self._windows.get(key)
            if slot is None:
                self._windows[key] = _Window(start=moment, count=1, window=window)
                return None
            if slot.count >= capacity:
                retry = math.ceil(window - (moment - slot.start))
                return max(int(retry), 1)
            slot.count += 1
            return None


def budget(scope: str) -> tuple[int, float]:
    default = _DEFAULTS.get(scope, (60, 60.0))
    raw = os.environ.get(f"RATE_LIMIT_{scope.upper()}", "").strip()
    if not raw:
        return default
    try:
        count_text, window_text = raw.split("/", 1)
        count = int(count_text)
        window = float(window_text)
    except ValueError:
        return default
    if count < 0 or window < 0:
        return default
    return count, window


def _peer(request: Request) -> str:
    if request.client is not None and request.client.host:
        return request.client.host
    return "unknown"


def trusted_proxy_hops() -> int:
    raw = os.environ.get("TRUSTED_PROXY_HOPS", "").strip()
    if not raw:
        return 0
    try:
        hops = int(raw)
    except ValueError:
        return 0
    return hops if hops > 0 else 0


def client_ip(request: Request) -> str:
    """Socket peer, unless TRUSTED_PROXY_HOPS says a proxy appended the client.

    The header is ignored by default. A caller who can reach the process
    directly can put anything in X-Forwarded-For, and that must not move them
    into a fresh rate-limit bucket. Set TRUSTED_PROXY_HOPS to the number of
    proxies that append an address (1 on Render). The client is that many
    hops from the right, so a prepended fake address does not count.

    Uvicorn must be started with ``--no-proxy-headers``. Its default trusts
    ``127.0.0.1`` and would rewrite ``request.client`` from this header before
    we see it, which is exactly how the local Vite proxy connects.
    """
    peer = _peer(request)
    hops = trusted_proxy_hops()
    if hops <= 0:
        return peer
    forwarded = request.headers.get("x-forwarded-for", "")
    parts = [part.strip() for part in forwarded.split(",") if part.strip()]
    if len(parts) < hops:
        return peer
    return parts[-hops]


def enforce(scope: str) -> Callable[[Request], None]:
    """Dependency factory. Limits are checked before the route body runs."""

    def dependency(request: Request) -> None:
        retry_after = request.app.state.limiter.hit(scope, client_ip(request))
        if retry_after is None:
            return
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    return dependency

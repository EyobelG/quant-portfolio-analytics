"""Browser origins allowed to call the API.

``CORS_ORIGINS`` is a comma-separated list. When it is unset the local Vite
dev and preview servers are allowed, so ``npm run dev`` keeps working.
Production must set the public web origin. A request with no Origin header
(curl, the Go agent) is not a browser call and is left alone. CORS is not
authentication: broker routes still require a bearer token.
"""

from __future__ import annotations

import os

from starlette.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

_LOCAL_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


def configured_origins() -> list[str]:
    raw = os.environ.get("CORS_ORIGINS")
    if raw is None or not raw.strip():
        return list(_LOCAL_ORIGINS)
    return [part.strip() for part in raw.split(",") if part.strip()]


class OriginEnvCORSMiddleware(CORSMiddleware):
    """Re-read ``CORS_ORIGINS`` per request so tests and restarts stay honest.

    The parent class snapshots the list at construction. Replacing
    ``allow_origins`` before delegating keeps an empty or updated env var from
    staying stuck on the list the process imported with. ``allow_all_origins``
    stays false: a blank config must not fall back to ``*``.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(
            app,
            allow_origins=configured_origins() or ["http://localhost"],
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Accept"],
            expose_headers=["Retry-After"],
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        self.allow_origins = configured_origins()
        self.allow_all_origins = False
        await super().__call__(scope, receive, send)

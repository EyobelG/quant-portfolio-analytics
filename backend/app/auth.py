"""Bearer token for the Alpaca paper-trading routes.

There is one paper account and no user store, so a shared secret matches the
threat model better than JWT: the token does not identify a person, it only
gates the broker. Callers send ``Authorization: Bearer <BROKER_API_TOKEN>``.

The value is read on each request so it can be rotated from the environment.
When it is unset the routes fail closed with 503. They do not become public.
"""

from __future__ import annotations

import hmac
import os
from typing import Annotated

from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer_scheme = HTTPBearer(auto_error=False, scheme_name="BrokerToken")


def broker_token_configured() -> str:
    return os.environ.get("BROKER_API_TOKEN", "").strip()


def require_broker_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer_scheme)],
) -> None:
    """FastAPI dependency. ``Security`` pulls the bearer header, including when it is absent."""
    expected = broker_token_configured()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="BROKER_API_TOKEN is not configured on this server",
        )
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    provided = credentials.credentials
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Invalid broker token")

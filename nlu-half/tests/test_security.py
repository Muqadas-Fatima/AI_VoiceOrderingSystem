"""Auth edge cases (M1 Task 7). Authorization is always keyed by the Cognito
subject, so a token that verifies but carries no usable ``sub`` must be
rejected at the edge instead of crashing a route or WebSocket handler."""
import asyncio

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from jose.exceptions import JWTError

from app.core import security


def _credentials(token="token"):
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def _patch_decoder(monkeypatch, claims):
    async def fake_decode(_token):
        return claims

    monkeypatch.setattr(security, "decode_cognito_token", fake_decode)


def test_get_current_user_strips_the_subject(monkeypatch):
    _patch_decoder(
        monkeypatch,
        {"sub": "  customer-sub  ", "token_use": "access", "custom:role": "customer"},
    )
    user = asyncio.run(security.get_current_user(_credentials()))
    assert user.sub == "customer-sub"
    assert user.role == "customer"


@pytest.mark.parametrize("claims", [
    {"token_use": "access", "custom:role": "customer"},
    {"sub": "   ", "token_use": "access", "custom:role": "customer"},
    {"sub": 123, "token_use": "access", "custom:role": "customer"},
])
def test_get_current_user_rejects_a_missing_or_malformed_subject(monkeypatch, claims):
    _patch_decoder(monkeypatch, claims)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(security.get_current_user(_credentials()))
    assert exc.value.status_code == 401


def test_get_current_user_still_requires_a_role(monkeypatch):
    _patch_decoder(monkeypatch, {"sub": "customer-sub", "token_use": "access"})
    with pytest.raises(HTTPException) as exc:
        asyncio.run(security.get_current_user(_credentials()))
    assert exc.value.status_code == 403


def _patch_verifier(monkeypatch, claims):
    """Stub out signature verification; exercise the claim checks in decode."""
    monkeypatch.setattr(security.jwt, "get_unverified_header", lambda _t: {"kid": "kid-1"})

    async def fake_key(_kid):
        return {"kty": "RSA"}

    monkeypatch.setattr(security, "_get_signing_key", fake_key)
    monkeypatch.setattr(security.jwt, "decode", lambda *a, **kw: dict(claims))


@pytest.mark.parametrize("claims", [
    {"token_use": "access"},
    {"sub": "", "token_use": "access"},
])
def test_decode_rejects_a_token_without_a_subject(monkeypatch, claims):
    # Use the configured client id so the test does not depend on a local .env.
    claims = {**claims, "client_id": security.settings.cognito_app_client_id}
    _patch_verifier(monkeypatch, claims)
    with pytest.raises(JWTError):
        asyncio.run(security.decode_cognito_token("token"))


def test_decode_accepts_a_well_formed_access_token(monkeypatch):
    claims = {
        "sub": "customer-sub",
        "token_use": "access",
        "client_id": security.settings.cognito_app_client_id,
    }
    _patch_verifier(monkeypatch, claims)
    assert asyncio.run(security.decode_cognito_token("token"))["sub"] == "customer-sub"

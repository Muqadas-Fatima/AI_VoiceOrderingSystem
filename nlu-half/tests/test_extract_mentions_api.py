"""Regression tests for POST /v1/nlu/extract-mentions.

The endpoint used to call a non-existent ``_detect_language_mix`` helper and
returned a 500 for every request. These tests call the route function directly
with an in-memory session store so they need no Redis or Postgres.
"""
import uuid

import pytest

from app.core.security import AuthenticatedUser
from app.routers import nlu as nlu_router
from app.schemas.nlu import Channel, ExtractMentionsRequest

pytestmark = pytest.mark.asyncio


class _FakeSessionStore:
    def __init__(self, *args, **kwargs):
        self.saved = {}

    async def init_if_absent(self, session_id, store_id, customer_id):
        return {
            "session_id": session_id,
            "store_id": store_id,
            "customer_id": customer_id,
            "channel": None,
            "draft_order_lines": [],
            "ambiguous_items": [],
            "not_found_items": [],
            "intent_history": [],
            "confirmed": False,
        }

    async def set(self, session_id, state):
        self.saved[session_id] = dict(state)


async def test_extract_mentions_returns_language_mix(monkeypatch):
    monkeypatch.setattr(nlu_router, "SessionStore", _FakeSessionStore)
    payload = ExtractMentionsRequest(
        session_id="session-1",
        store_id=uuid.uuid4(),
        input_text="do kilo chawal aur ek dozen anday",
        channel=Channel.CHAT,
    )
    user = AuthenticatedUser(sub=str(uuid.uuid4()), role="customer", claims={})

    response = await nlu_router.extract_mentions(payload=payload, user=user)

    assert response.intent == "add_item"
    assert response.language_detected == ["ur", "en"]
    assert len(response.mentions) == 2


async def test_extract_mentions_english_turn(monkeypatch):
    monkeypatch.setattr(nlu_router, "SessionStore", _FakeSessionStore)
    payload = ExtractMentionsRequest(
        session_id="session-2",
        store_id=uuid.uuid4(),
        input_text="two bags of rice",
        channel=Channel.VOICE,
    )
    user = AuthenticatedUser(sub=str(uuid.uuid4()), role="service", claims={})

    response = await nlu_router.extract_mentions(payload=payload, user=user)

    assert response.language_detected == ["en"]
    assert response.mentions

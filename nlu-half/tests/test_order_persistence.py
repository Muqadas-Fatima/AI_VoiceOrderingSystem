"""Order confirmation persistence (M1 Tasks 4 and 6).

Pure tests run everywhere. The DB-backed tests skip automatically when
PostgreSQL is not reachable (same policy as the validation-gate suite).
"""
import uuid
from decimal import Decimal
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select

from app.models.db_models import Customer, Order, OrderLineItemRecord
from app.schemas.order import ConfirmedOrder, OrderIntent, OrderLineItem
from app.services import order_dialog_service as od
from app.services import order_persistence_service as ops

SECRET = "unit-test-only-signing-secret"


@pytest.fixture(autouse=True)
def signing_secret(monkeypatch):
    """Keep tests independent of a developer's local .env."""
    monkeypatch.setattr(ops, "get_settings", lambda: SimpleNamespace(hmac_signing_secret=SECRET))


def make_order(store_id, product, *, quantity=2, session_id=None, line_id="line-1"):
    return ConfirmedOrder(
        session_id=str(session_id or uuid.uuid4()),
        store_id=store_id,
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=[
            OrderLineItem(
                line_id=line_id,
                product_id=product.product_id,
                matched_name="stale name from draft",
                quantity=quantity,
                unit="kg",
                unit_price=1,
                raw_mention="chawal",
            )
        ],
        signature="",
    )


def test_customer_id_is_stable_and_store_scoped():
    store_a, store_b = uuid.uuid4(), uuid.uuid4()
    sub = str(uuid.uuid4())

    first = ops.derive_customer_id(store_a, sub)
    assert first == ops.derive_customer_id(store_a, sub)
    assert first != ops.derive_customer_id(store_b, sub)
    assert first.version == 5


def test_customer_id_requires_a_subject():
    with pytest.raises(ValueError):
        ops.derive_customer_id(uuid.uuid4(), "  ")


def test_order_number_is_human_readable_and_stable():
    order_id = uuid.UUID("12345678-aaaa-bbbb-cccc-dddddddddddd")
    assert ops.order_number_for(order_id) == "RS-12345678"
    assert ops.order_number_for(order_id) == ops.order_number_for(order_id)


def test_signing_round_trips_and_detects_tampering():
    product = type("P", (), {"product_id": uuid.uuid4()})()
    order = make_order(uuid.uuid4(), product)

    signed = ops.sign_confirmed_order(order, SECRET)

    assert len(signed.signature) == 64
    assert signed.verify_signature(SECRET) is True
    assert signed.verify_signature("different-secret") is False

    tampered = signed.model_copy(update={"lines": [signed.lines[0].model_copy(update={"quantity": 99})]})
    assert tampered.verify_signature(SECRET) is False


def test_plain_test_secret_is_rejected():
    with pytest.raises(ops.HmacSecretMissingError):
        ops._resolve_secret("test-secret")
    with pytest.raises(ops.HmacSecretMissingError):
        ops._resolve_secret("")


def test_duplicate_lines_are_aggregated():
    product_id = uuid.uuid4()
    order = ConfirmedOrder(
        session_id=str(uuid.uuid4()),
        store_id=uuid.uuid4(),
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=[
            OrderLineItem(
                product_id=product_id, matched_name="Rice", quantity=2, unit="kg",
                unit_price=100, raw_mention="chawal",
            ),
            OrderLineItem(
                product_id=product_id, matched_name="Rice", quantity=3, unit="kg",
                unit_price=100, raw_mention="chawal",
            ),
        ],
        signature="",
    )

    assert ops._aggregate_quantities(order) == {product_id: Decimal("5")}


@pytest.mark.asyncio
async def test_persists_order_and_decrements_stock(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]
    session_id = uuid.uuid4()
    customer_id = ops.derive_customer_id(store.store_id, "cognito-sub-1")
    order = make_order(store.store_id, rice, quantity=2, session_id=session_id)

    persisted = await ops.persist_confirmed_order(
        db_session, order=order, store_id=store.store_id, customer_id=customer_id, secret=SECRET
    )

    assert persisted.order_number == ops.order_number_for(persisted.order_id)
    assert persisted.total_amount == float(rice.price) * 2

    stored = await db_session.get(Order, persisted.order_id)
    assert stored is not None
    assert stored.confirmed is True
    assert stored.stage == "CONFIRMED"
    assert stored.session_id == session_id
    assert stored.customer_id == customer_id
    assert stored.hmac_signature == persisted.signature
    assert len(stored.hmac_signature) == 64

    lines = (
        await db_session.execute(
            select(OrderLineItemRecord).where(OrderLineItemRecord.order_id == persisted.order_id)
        )
    ).scalars().all()
    assert len(lines) == 1
    assert lines[0].product_id == rice.product_id
    assert float(lines[0].quantity) == 2
    assert float(lines[0].unit_price) == float(rice.price)
    assert lines[0].matched_name == rice.name_en

    customer = await db_session.get(Customer, customer_id)
    assert customer is not None and customer.store_id == store.store_id

    await db_session.refresh(rice)
    assert float(rice.in_stock_qty) == 98.0


@pytest.mark.asyncio
async def test_stock_race_rolls_back_the_whole_order(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]
    order = make_order(store.store_id, rice, quantity=101)  # more than the fixture's 100

    before = (
        await db_session.execute(select(func.count()).select_from(Order))
    ).scalar_one()

    with pytest.raises(ops.InsufficientStockError):
        await ops.persist_confirmed_order(
            db_session, order=order, store_id=store.store_id, secret=SECRET
        )

    after = (
        await db_session.execute(select(func.count()).select_from(Order))
    ).scalar_one()
    assert after == before
    await db_session.refresh(rice)
    assert float(rice.in_stock_qty) == 100.0


@pytest.mark.asyncio
async def test_second_confirmation_uses_the_remaining_stock(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]

    await ops.persist_confirmed_order(
        db_session, order=make_order(store.store_id, rice, quantity=99),
        store_id=store.store_id, secret=SECRET,
    )
    await db_session.refresh(rice)
    assert float(rice.in_stock_qty) == 1.0

    with pytest.raises(ops.InsufficientStockError):
        await ops.persist_confirmed_order(
            db_session, order=make_order(store.store_id, rice, quantity=2),
            store_id=store.store_id, secret=SECRET,
        )


@pytest.mark.asyncio
class _MemoryStore:
    def __init__(self, state):
        self.state = state

    async def init_if_absent(self, session_id, store_id, customer_id):
        return self.state

    async def set(self, session_id, state):
        self.state.update(state)


@pytest.mark.asyncio
async def test_dialog_confirmation_persists_and_clears_the_session(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]
    session_id = str(uuid.uuid4())
    customer_id = ops.derive_customer_id(store.store_id, "cognito-sub-dialog")
    state = {
        "session_id": session_id,
        "store_id": str(store.store_id),
        "customer_id": str(customer_id),
        "channel": "chat",
        "draft_order_lines": [
            {"product_id": str(rice.product_id), "quantity": 2, "raw_mention": "chawal", "note": None}
        ],
        "ambiguous_items": [],
        "not_found_items": [],
        "intent_history": [],
        "confirmed": False,
        "processed_turns": [],
    }

    result = await od.process_turn(
        db_session,
        _MemoryStore(state),
        session_id=session_id,
        store_id=store.store_id,
        transcript="confirm my order",
        items=[],
        customer_id=customer_id,
        persist=True,
        write_file=False,
    )

    assert result["status"] == "confirmed"
    assert result["order_id"] and result["order_number"].startswith("RS-")
    stored = await db_session.get(Order, uuid.UUID(result["order_id"]))
    assert stored is not None and stored.confirmed is True
    assert state["draft_order_lines"] == []


@pytest.mark.asyncio
async def test_dialog_keeps_the_draft_when_persistence_fails(
    db_session, sample_store_and_products, monkeypatch
):
    store, products = sample_store_and_products
    rice = products[0]
    session_id = str(uuid.uuid4())
    state = {
        "session_id": session_id,
        "store_id": str(store.store_id),
        "customer_id": None,
        "channel": "chat",
        "draft_order_lines": [
            {"product_id": str(rice.product_id), "quantity": 2, "raw_mention": "chawal", "note": None}
        ],
        "ambiguous_items": [],
        "not_found_items": [],
        "intent_history": [],
        "confirmed": False,
        "processed_turns": [],
    }

    async def out_of_stock(*args, **kwargs):
        raise ops.InsufficientStockError(
            [{"product_id": str(rice.product_id), "name": rice.name_en,
              "requested": 2, "available": 0}]
        )

    monkeypatch.setattr(ops, "persist_confirmed_order", out_of_stock)

    result = await od.process_turn(
        db_session,
        _MemoryStore(state),
        session_id=session_id,
        store_id=store.store_id,
        transcript="confirm my order",
        items=[],
        persist=True,
        write_file=False,
    )

    assert result["status"] == "validation_failed"
    assert result["reason"] == "insufficient_stock"
    assert len(state["draft_order_lines"]) == 1  # customer can adjust and retry


@pytest.mark.asyncio
async def test_rejects_a_non_uuid_session_id(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    order = make_order(store.store_id, products[0], session_id="not-a-uuid")

    with pytest.raises(ops.InvalidOrderError):
        await ops.persist_confirmed_order(
            db_session, order=order, store_id=store.store_id, secret=SECRET
        )

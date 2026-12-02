"""REST order endpoints (M1 Task 5). DB-backed tests skip without PostgreSQL."""
import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.core.security import AuthenticatedUser
from app.routers.orders import get_order, list_orders, place_order
from app.schemas.order import PlaceOrderLine, PlaceOrderRequest
from app.services import order_persistence_service as ops

SECRET = "unit-test-only-signing-secret"


@pytest.fixture(autouse=True)
def signing_secret(monkeypatch):
    """Keep the route tests independent of a developer's local .env."""
    monkeypatch.setattr(ops, "get_settings", lambda: SimpleNamespace(hmac_signing_secret=SECRET))


def customer(sub="customer-a", **claims):
    return AuthenticatedUser(sub=sub, role="customer", claims=claims)


def owner(sub="owner-a"):
    return AuthenticatedUser(sub=sub, role="owner", claims={})


def payload_for(store, lines, *, session_id=None, payment_method="cod"):
    return PlaceOrderRequest(
        session_id=session_id or uuid.uuid4(),
        store_id=store.store_id,
        channel="chat",
        payment_method=payment_method,
        lines=lines,
    )


def line_for(product, quantity=2):
    return PlaceOrderLine(product_id=product.product_id, quantity=quantity, raw_mention="chawal")


def test_request_rejects_empty_or_invalid_checkout():
    with pytest.raises(ValidationError):
        PlaceOrderRequest(session_id=uuid.uuid4(), store_id=uuid.uuid4(), lines=[])
    with pytest.raises(ValidationError):
        PlaceOrderRequest(
            session_id="not-a-uuid", store_id=uuid.uuid4(),
            lines=[PlaceOrderLine(product_id=uuid.uuid4(), quantity=1)],
        )
    with pytest.raises(ValidationError):
        PlaceOrderRequest(
            session_id=uuid.uuid4(), store_id=uuid.uuid4(), channel="sms",
            lines=[PlaceOrderLine(product_id=uuid.uuid4(), quantity=1)],
        )


@pytest.mark.asyncio
async def test_place_order_persists_and_returns_stamped_lines(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]
    user = customer(email="ayesha@example.com")

    response = await place_order(
        payload=payload_for(store, [line_for(rice, 2)]), db=db_session, user=user
    )

    assert response.order_number.startswith("RS-")
    assert response.total_amount == float(rice.price) * 2
    assert response.confirmed is True and response.stage == "CONFIRMED"
    assert response.payment_method == "cod"
    assert response.customer_id == ops.derive_customer_id(store.store_id, user.sub)
    assert response.customer_name == "ayesha@example.com"
    assert len(response.lines) == 1
    assert response.lines[0].matched_name == rice.name_en
    assert response.lines[0].unit_price == float(rice.price)
    assert response.lines[0].line_total == float(rice.price) * 2
    assert response.hmac_signature and len(response.hmac_signature) == 64

    await db_session.refresh(rice)
    assert float(rice.in_stock_qty) == 98.0


@pytest.mark.asyncio
async def test_list_orders_is_scoped_to_the_customer(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    placed = await place_order(
        payload=payload_for(store, [line_for(products[0], 1)]), db=db_session, user=customer("a")
    )

    mine = await list_orders(
        store_id=store.store_id, limit=50, offset=0, db=db_session, user=customer("a")
    )
    theirs = await list_orders(
        store_id=store.store_id, limit=50, offset=0, db=db_session, user=customer("b")
    )
    owner_view = await list_orders(
        store_id=store.store_id, limit=50, offset=0, db=db_session, user=owner()
    )

    assert [o.order_id for o in mine.orders] == [placed.order_id]
    assert mine.count == 1
    assert theirs.count == 0
    assert owner_view.count == 1
    assert owner_view.orders[0].item_count == 1
    assert owner_view.orders[0].customer_phone  # placeholder is populated


@pytest.mark.asyncio
async def test_get_order_blocks_other_customers_but_allows_owner(
    db_session, sample_store_and_products
):
    store, products = sample_store_and_products
    placed = await place_order(
        payload=payload_for(store, [line_for(products[0], 1)]), db=db_session, user=customer("a")
    )

    mine = await get_order(order_id=placed.order_id, db=db_session, user=customer("a"))
    assert mine.order_id == placed.order_id

    with pytest.raises(HTTPException) as exc:
        await get_order(order_id=placed.order_id, db=db_session, user=customer("b"))
    assert exc.value.status_code == 404

    as_owner = await get_order(order_id=placed.order_id, db=db_session, user=owner())
    assert as_owner.order_id == placed.order_id

    with pytest.raises(HTTPException) as missing:
        await get_order(order_id=uuid.uuid4(), db=db_session, user=owner())
    assert missing.value.status_code == 404


@pytest.mark.asyncio
async def test_stock_shortage_is_reported_as_422_by_the_gate(
    db_session, sample_store_and_products
):
    store, products = sample_store_and_products
    rice = products[0]

    with pytest.raises(HTTPException) as exc:
        await place_order(
            payload=payload_for(store, [line_for(rice, 101)]), db=db_session, user=customer()
        )

    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "validation_failed"
    assert any(e["code"] == "insufficient_stock" for e in exc.value.detail["errors"])


@pytest.mark.asyncio
async def test_locked_stock_race_is_reported_as_409(
    db_session, sample_store_and_products, monkeypatch
):
    store, products = sample_store_and_products

    async def out_of_stock(*args, **kwargs):
        raise ops.InsufficientStockError(
            [{"product_id": str(products[0].product_id), "name": products[0].name_en,
              "requested": 2, "available": 0}]
        )

    monkeypatch.setattr(ops, "persist_confirmed_order", out_of_stock)

    with pytest.raises(HTTPException) as exc:
        await place_order(
            payload=payload_for(store, [line_for(products[0], 2)]), db=db_session, user=customer()
        )

    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "insufficient_stock"


@pytest.mark.asyncio
async def test_unknown_product_is_rejected(db_session, sample_store_and_products):
    store, _ = sample_store_and_products

    with pytest.raises(HTTPException) as exc:
        await place_order(
            payload=payload_for(store, [PlaceOrderLine(product_id=uuid.uuid4(), quantity=1)]),
            db=db_session,
            user=customer(),
        )

    assert exc.value.status_code == 422
    assert any(e["code"] == "product_not_in_catalog" for e in exc.value.detail["errors"])

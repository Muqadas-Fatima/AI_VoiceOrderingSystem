"""
Adversarial hallucination test suite — Foundation Plan §9: "must exist
alongside the validation-gate/ build in Phase 2, since 'zero hallucinated
products' is a hard PRD requirement" (PRD §7, TDD §12).

These tests deliberately construct draft orders that reference product_ids
NOT present in the store's live catalog (simulating what would happen if
an LLM ever emitted a hallucinated ID despite the schema-enum constraint
upstream) and assert the gate rejects 100% of them.
"""
import uuid
from types import SimpleNamespace

import pytest

from app.models.db_models import Product
from app.schemas.order import DraftOrderJSON, OrderIntent, OrderLineItem
from app.services.validation_service import validate_draft_order

pytestmark = pytest.mark.asyncio


async def test_rejects_product_id_not_in_catalog(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    hallucinated_id = uuid.uuid4()  # guaranteed not to exist in the fixture

    draft = DraftOrderJSON(
        session_id="sess-1",
        store_id=store.store_id,
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=[
            OrderLineItem(
                product_id=hallucinated_id,
                matched_name="Fabricated Product",
                quantity=1,
                unit="kg",
                unit_price=999,
                raw_mention="something not in the catalog",
            )
        ],
    )

    result = await validate_draft_order(db_session, draft)

    assert result.valid is False
    assert result.order is None
    assert any(e.code == "product_not_in_catalog" for e in result.errors)


async def test_rejects_product_from_a_different_store(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    other_store_id = uuid.uuid4()

    draft = DraftOrderJSON(
        session_id="sess-2",
        store_id=other_store_id,  # different store than the products belong to
        intent=OrderIntent.ADD_ITEM,
        channel="voice",
        lines=[
            OrderLineItem(
                product_id=products[0].product_id,
                matched_name=products[0].name_en,
                quantity=1,
                unit="kg",
                unit_price=320,
                raw_mention="chawal",
            )
        ],
    )

    result = await validate_draft_order(db_session, draft)

    assert result.valid is False
    assert any(e.code == "product_not_in_catalog" for e in result.errors)


async def test_rejects_quantity_exceeding_max_order_qty(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]  # max_order_qty=20

    draft = DraftOrderJSON(
        session_id="sess-3",
        store_id=store.store_id,
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=[
            OrderLineItem(
                product_id=rice.product_id,
                matched_name=rice.name_en,
                quantity=999,
                unit="kg",
                unit_price=320,
                raw_mention="do sou kilo chawal",
            )
        ],
    )

    result = await validate_draft_order(db_session, draft)

    assert result.valid is False
    assert any(e.code == "quantity_exceeds_max" for e in result.errors)


async def test_accepts_valid_order_and_restamps_price_from_live_catalog(db_session, sample_store_and_products):
    store, products = sample_store_and_products
    rice = products[0]

    draft = DraftOrderJSON(
        session_id="sess-4",
        store_id=store.store_id,
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=[
            OrderLineItem(
                product_id=rice.product_id,
                matched_name="stale name the LLM might have echoed",
                quantity=2,
                unit="kg",
                unit_price=1,  # deliberately wrong — gate must re-stamp from DB
                raw_mention="do kilo chawal",
            )
        ],
    )

    result = await validate_draft_order(db_session, draft)

    assert result.valid is True
    assert result.order is not None
    assert result.order.lines[0].unit_price == float(rice.price)
    assert result.order.lines[0].matched_name == rice.name_en


@pytest.mark.parametrize("hallucinated_count", [1, 5, 20])
async def test_rejects_100_percent_of_hallucinated_lines_in_mixed_order(
    db_session, sample_store_and_products, hallucinated_count
):
    """Mixed order: some real lines, some hallucinated — gate must reject
    the whole order (fail closed), not silently drop the bad lines."""
    store, products = sample_store_and_products

    lines = [
        OrderLineItem(
            product_id=products[0].product_id,
            matched_name=products[0].name_en,
            quantity=1,
            unit="kg",
            unit_price=320,
            raw_mention="chawal",
        )
    ]
    for _ in range(hallucinated_count):
        lines.append(
            OrderLineItem(
                product_id=uuid.uuid4(),
                matched_name="Fabricated",
                quantity=1,
                unit="pcs",
                unit_price=1,
                raw_mention="fabricated item",
            )
        )

    draft = DraftOrderJSON(
        session_id="sess-5",
        store_id=store.store_id,
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=lines,
    )

    result = await validate_draft_order(db_session, draft)

    assert result.valid is False
    assert len([e for e in result.errors if e.code == "product_not_in_catalog"]) == hallucinated_count


# =====================================================================
# Stock availability (M1 Task 3)
# =====================================================================

class _FakeScalars(list):
    def all(self):
        return list(self)


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return _FakeScalars(self._rows)


class _FakeSession:
    """Minimal stand-in for AsyncSession — the gate only calls execute()."""

    def __init__(self, products):
        self.products = products

    async def execute(self, _stmt):
        return _FakeResult(self.products)


def _stock_product(**overrides):
    defaults = dict(
        product_id=uuid.uuid4(),
        name_en="Low Stock Item",
        unit="kg",
        price=100.0,
        in_stock_qty=5,
        max_order_qty=50,
        is_active=True,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


_FAKE_STORE_ID = uuid.uuid4()


def _stock_draft(store_id, product_id, quantities):
    return DraftOrderJSON(
        session_id="stock-sess",
        store_id=store_id,
        intent=OrderIntent.ADD_ITEM,
        channel="chat",
        lines=[
            OrderLineItem(
                product_id=product_id,
                matched_name="stale name",
                quantity=qty,
                unit="kg",
                unit_price=1,
                raw_mention="low stock item",
            )
            for qty in quantities
        ],
    )


async def test_rejects_quantity_above_in_stock_qty():
    product = _stock_product()
    draft = _stock_draft(_FAKE_STORE_ID, product.product_id, [6])

    result = await validate_draft_order(_FakeSession([product]), draft)

    assert result.valid is False
    assert result.order is None
    assert [e.code for e in result.errors] == ["insufficient_stock"]


async def test_aggregates_duplicate_lines_against_available_stock():
    """3 + 3 of a product with 5 in stock must fail even though each line fits."""
    product = _stock_product(in_stock_qty=5)
    draft = _stock_draft(_FAKE_STORE_ID, product.product_id, [3, 3])

    result = await validate_draft_order(_FakeSession([product]), draft)

    assert result.valid is False
    assert any(e.code == "insufficient_stock" for e in result.errors)


async def test_accepts_quantity_exactly_equal_to_stock():
    product = _stock_product(in_stock_qty=5)
    draft = _stock_draft(_FAKE_STORE_ID, product.product_id, [5])

    result = await validate_draft_order(_FakeSession([product]), draft)

    assert result.valid is True
    assert result.order is not None


async def test_rejects_out_of_stock_product():
    product = _stock_product(in_stock_qty=0)
    draft = _stock_draft(_FAKE_STORE_ID, product.product_id, [1])

    result = await validate_draft_order(_FakeSession([product]), draft)

    assert result.valid is False
    assert [e.code for e in result.errors] == ["insufficient_stock"]


async def test_stock_check_uses_live_catalog_row(db_session, sample_store_and_products):
    """DB-backed proof that the gate reads in_stock_qty from Postgres."""
    store, _ = sample_store_and_products
    low_stock = Product(
        store_id=store.store_id,
        name_en="Limited Ghee 1kg",
        unit="kg",
        price=500.00,
        in_stock_qty=3,
        max_order_qty=10,
        embedding=None,
    )
    db_session.add(low_stock)
    await db_session.commit()

    draft = _stock_draft(store.store_id, low_stock.product_id, [4])

    result = await validate_draft_order(db_session, draft)

    assert result.valid is False
    assert [e.code for e in result.errors] == ["insufficient_stock"]

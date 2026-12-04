"""Atomic persistence for a confirmed order (M1 Tasks 4 and 6).

The customer's confirmation is the single moment where an in-memory draft
becomes system-of-record state. Everything that must agree — the ``orders``
row, its ``order_line_items``, the HMAC seal and the stock decrement — is
written in one database transaction. Product rows are locked with
``SELECT ... FOR UPDATE`` and stock is re-checked against the locked rows, so
two simultaneous confirmations cannot oversell the same unit.
"""
import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.models.db_models import Customer, Order, OrderLineItemRecord, Product
from app.schemas.order import ConfirmedOrder, OrderLineItem

ORDER_NUMBER_PREFIX = "RS-"
MAX_LINE_QUANTITY = Decimal("500")
PHONE_PLACEHOLDER_LENGTH = 32

# Stable namespace for deriving a per-store customer id from a Cognito sub.
# Changing this value would orphan every previously created customer.
_CUSTOMER_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL, "https://retailspeak.ai/cognito-customer"
)


class OrderPersistenceError(RuntimeError):
    """A confirmation that must not be saved. Carries a client-safe reason."""

    code = "order_not_saved"


class InvalidOrderError(OrderPersistenceError):
    code = "invalid_order"


class HmacSecretMissingError(OrderPersistenceError):
    code = "hmac_secret_missing"


class InsufficientStockError(OrderPersistenceError):
    code = "insufficient_stock"

    def __init__(self, shortages: list[dict]):
        self.shortages = shortages
        detail = ", ".join(
            f"{s['name']}: requested {s['requested']:g}, available {s['available']:g}"
            for s in shortages
        )
        super().__init__(f"insufficient stock ({detail})")


@dataclass(frozen=True)
class PersistedOrder:
    order_id: uuid.UUID
    order_number: str
    total_amount: float
    signature: str
    confirmed_at: datetime


def derive_customer_id(store_id: uuid.UUID, cognito_sub: str) -> uuid.UUID:
    """Map a Cognito subject to a stable, per-store ``customers.customer_id``.

    Cognito subs are stable for the lifetime of the user pool; including the
    store keeps the row compatible with ``customers``' per-store uniqueness
    and avoids using an identity-provider id as a global primary key.
    """
    sub = (cognito_sub or "").strip()
    if not sub:
        raise ValueError("cognito_sub must not be empty")
    return uuid.uuid5(_CUSTOMER_NAMESPACE, f"{store_id}:{sub}")


def order_number_for(order_id: uuid.UUID) -> str:
    """Human-facing reference derived from the immutable order UUID."""
    return f"{ORDER_NUMBER_PREFIX}{order_id.hex[:8].upper()}"


def unsigned_confirmed_order(payload: dict) -> ConfirmedOrder:
    """Build a ConfirmedOrder from the dialog result; the signature is generated
    by :func:`persist_confirmed_order` once line prices are re-stamped."""
    return ConfirmedOrder(**payload, signature="")


def sign_confirmed_order(order: ConfirmedOrder, secret: str) -> ConfirmedOrder:
    unsigned = order.model_copy(update={"signature": ""})
    payload = unsigned.model_dump_json(exclude={"signature"})
    signature = ConfirmedOrder.compute_signature(payload, secret)
    return order.model_copy(update={"signature": signature})


def _resolve_secret(explicit: str | None) -> str:
    secret = explicit if explicit is not None else get_settings().hmac_signing_secret
    if not secret or secret.strip() in {"", "test-secret"}:
        raise HmacSecretMissingError(
            "HMAC_SIGNING_SECRET is not configured; refusing to save an unsigned order"
        )
    return secret


def _aggregate_quantities(order: ConfirmedOrder) -> dict[uuid.UUID, Decimal]:
    totals: dict[uuid.UUID, Decimal] = {}
    for line in order.lines:
        quantity = Decimal(str(line.quantity))
        if quantity <= 0:
            raise InvalidOrderError(f"line {line.line_id} has a non-positive quantity")
        if quantity > MAX_LINE_QUANTITY:
            raise InvalidOrderError(
                f"line {line.line_id} quantity {quantity:g} exceeds the {MAX_LINE_QUANTITY:g} limit"
            )
        totals[line.product_id] = totals.get(line.product_id, Decimal("0")) + quantity

    if not totals:
        raise InvalidOrderError("an order must contain at least one line item")
    for product_id, quantity in totals.items():
        if quantity > MAX_LINE_QUANTITY:
            raise InvalidOrderError(
                f"total quantity {quantity:g} for product {product_id} exceeds "
                f"the {MAX_LINE_QUANTITY:g} limit"
            )
    return totals


async def _ensure_customer(
    db: AsyncSession,
    *,
    store_id: uuid.UUID,
    customer_id: uuid.UUID | None,
    customer_name: str | None = None,
) -> Customer | None:
    if customer_id is None:
        return None

    name = (customer_name or "").strip()[:255] or None
    customer = await db.get(Customer, customer_id)
    if customer is not None:
        if customer.store_id != store_id:
            raise InvalidOrderError("customer does not belong to this store")
        if customer.name is None and name is not None:
            customer.name = name
        return customer

    customer = Customer(
        customer_id=customer_id,
        store_id=store_id,
        # customers.phone_number is NOT NULL in the shared schema. The compact
        # UUID is a deterministic 32-char placeholder until the profile flow
        # collects a real E.164 number.
        phone_number=customer_id.hex[:PHONE_PLACEHOLDER_LENGTH],
        name=name,
    )
    db.add(customer)
    await db.flush()
    return customer


def _stamped_order(
    order: ConfirmedOrder,
    products: dict[uuid.UUID, Product],
    *,
    store_id: uuid.UUID,
    customer_id: uuid.UUID | None,
) -> ConfirmedOrder:
    lines: list[OrderLineItem] = []
    for line in order.lines:
        product = products[line.product_id]
        lines.append(
            line.model_copy(
                update={
                    "matched_name": product.name_en,
                    "unit": product.unit,
                    "unit_price": float(product.price),
                }
            )
        )
    return order.model_copy(
        update={
            "lines": lines,
            "store_id": store_id,
            "customer_id": customer_id,
            "signature": "",
        }
    )


async def persist_confirmed_order(
    db: AsyncSession,
    *,
    order: ConfirmedOrder,
    store_id: uuid.UUID,
    customer_id: uuid.UUID | None = None,
    customer_name: str | None = None,
    payment_method: str | None = None,
    secret: str | None = None,
    commit: bool = True,
) -> PersistedOrder:
    """Insert the order, its lines and the stock decrement atomically.

    Raises :class:`InsufficientStockError` if the locked rows no longer have
    enough stock; no partial order is written in that case.
    """
    if order.store_id != store_id:
        raise InvalidOrderError("order.store_id does not match the target store")

    signing_secret = _resolve_secret(secret)

    try:
        session_uuid = uuid.UUID(str(order.session_id))
    except (ValueError, AttributeError) as exc:
        raise InvalidOrderError("session_id must be a UUID") from exc

    quantities = _aggregate_quantities(order)
    product_ids = list(quantities)

    try:
        stmt = (
            select(Product)
            .where(
                Product.product_id.in_(product_ids),
                Product.store_id == store_id,
                Product.is_active.is_(True),
            )
            .with_for_update()
        )
        result = await db.execute(stmt)
        products = {p.product_id: p for p in result.scalars().all()}

        missing = [product_id for product_id in product_ids if product_id not in products]
        if missing:
            raise InvalidOrderError(
                "one or more products are not active products in this store: "
                + ", ".join(str(product_id) for product_id in missing)
            )

        shortages: list[dict] = []
        for product_id, requested in quantities.items():
            product = products[product_id]
            available = Decimal(product.in_stock_qty or 0)
            if requested > available:
                shortages.append(
                    {
                        "product_id": str(product_id),
                        "name": product.name_en,
                        "requested": float(requested),
                        "available": float(available),
                    }
                )
        if shortages:
            raise InsufficientStockError(shortages)

        await _ensure_customer(
            db, store_id=store_id, customer_id=customer_id, customer_name=customer_name
        )

        # Re-stamp every line from the locked catalog row so the persisted and
        # signed values are the ones actually charged, not a stale snapshot.
        final_order = _stamped_order(
            order, products, store_id=store_id, customer_id=customer_id
        )
        signed_order = sign_confirmed_order(final_order, signing_secret)

        total_amount = sum(
            (Decimal(str(line.quantity)) * Decimal(str(line.unit_price)) for line in signed_order.lines),
            Decimal("0"),
        ).quantize(Decimal("0.01"))

        db_order = Order(
            order_id=uuid.uuid4(),
            session_id=session_uuid,
            store_id=store_id,
            customer_id=customer_id,
            stage="CONFIRMED",
            total_amount=total_amount,
            payment_method=(payment_method or None),
            confirmed=True,
            confirmed_at=signed_order.confirmed_at,
            hmac_signature=signed_order.signature,
        )
        db.add(db_order)

        for line in signed_order.lines:
            if len(line.line_id) > 64:
                raise InvalidOrderError("line_id exceeds the 64-character column limit")
            db.add(
                OrderLineItemRecord(
                    order_id=db_order.order_id,
                    line_id=line.line_id,
                    product_id=line.product_id,
                    matched_name=line.matched_name[:255],
                    raw_mention=(line.raw_mention or "")[:255],
                    quantity=Decimal(str(line.quantity)),
                    unit=line.unit[:32],
                    unit_price=Decimal(str(line.unit_price)),
                    confidence=Decimal(str(line.confidence)),
                )
            )

        # One transaction: order + lines + stock all move together.
        for product_id, requested in quantities.items():
            product = products[product_id]
            product.in_stock_qty = Decimal(product.in_stock_qty or 0) - requested

        await db.flush()
        if commit:
            await db.commit()
    except OrderPersistenceError:
        await db.rollback()
        raise
    except Exception:
        await db.rollback()
        raise

    return PersistedOrder(
        order_id=db_order.order_id,
        order_number=order_number_for(db_order.order_id),
        total_amount=float(total_amount),
        signature=signed_order.signature,
        confirmed_at=signed_order.confirmed_at,
    )

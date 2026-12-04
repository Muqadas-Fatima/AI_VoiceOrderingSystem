"""Order REST endpoints (M1 Task 5).

The browser checkout and the customer order-history page talk to these
routes. They are intentionally thin: the same validation gate and atomic
persistence service used by the voice/text confirmation flow are reused, so
an order placed by REST is indistinguishable from one placed by voice.

Scoping rules:
  * customer/service tokens only ever see orders whose ``customer_id`` is
    derived from their own Cognito subject for the requested store;
  * owner tokens can list/read every confirmed order in a store.
"""
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.security import AuthenticatedUser, require_roles
from app.database import get_db
from app.models.db_models import Order, OrderLineItemRecord
from app.schemas.order import (
    DraftOrderJSON,
    OrderIntent,
    OrderLineItem,
    OrderLineResponse,
    OrderListResponse,
    OrderResponse,
    OrderSummary,
    PlaceOrderRequest,
)
from app.services import order_persistence_service
from app.services.validation_service import validate_draft_order

router = APIRouter(prefix="/v1/orders", tags=["orders"])
logger = logging.getLogger(__name__)

ORDER_ROLES = ("customer", "service", "owner")


def _customer_id_for(user: AuthenticatedUser, store_id: uuid.UUID) -> uuid.UUID:
    return order_persistence_service.derive_customer_id(store_id, user.sub)


def _customer_name_for(user: AuthenticatedUser) -> str | None:
    for claim in ("email", "cognito:username", "username"):
        value = user.claims.get(claim)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


async def _load_order(db: AsyncSession, order_id: uuid.UUID) -> Order | None:
    stmt = (
        select(Order)
        .options(selectinload(Order.line_items), selectinload(Order.customer))
        .where(Order.order_id == order_id)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


def _line_payload(line: OrderLineItemRecord) -> OrderLineResponse:
    quantity = float(line.quantity)
    unit_price = float(line.unit_price)
    return OrderLineResponse(
        line_id=line.line_id,
        product_id=line.product_id,
        matched_name=line.matched_name,
        raw_mention=line.raw_mention,
        quantity=quantity,
        unit=line.unit,
        unit_price=unit_price,
        line_total=round(quantity * unit_price, 2),
        confidence=float(line.confidence),
    )


def _base_payload(order: Order) -> dict:
    customer = order.customer
    return {
        "order_id": order.order_id,
        "order_number": order_persistence_service.order_number_for(order.order_id),
        "session_id": order.session_id,
        "store_id": order.store_id,
        "customer_id": order.customer_id,
        "stage": order.stage,
        "total_amount": float(order.total_amount),
        "payment_method": order.payment_method,
        "confirmed": order.confirmed,
        "confirmed_at": order.confirmed_at,
        "created_at": order.created_at,
        "item_count": len(order.line_items),
        "customer_name": customer.name if customer else None,
        "customer_phone": customer.phone_number if customer else None,
    }


def _order_response(order: Order) -> OrderResponse:
    return OrderResponse(
        **_base_payload(order),
        hmac_signature=order.hmac_signature,
        lines=[_line_payload(line) for line in order.line_items],
    )


def _order_summary(order: Order) -> OrderSummary:
    return OrderSummary(**_base_payload(order))


@router.post("", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
async def place_order(
    payload: PlaceOrderRequest,
    db: AsyncSession = Depends(get_db),
    user: AuthenticatedUser = Depends(require_roles("customer", "service")),
) -> OrderResponse:
    """Validate a checkout payload, then save it and decrement stock atomically."""
    customer_id = _customer_id_for(user, payload.store_id)

    draft = DraftOrderJSON(
        session_id=str(payload.session_id),
        store_id=payload.store_id,
        customer_id=customer_id,
        intent=OrderIntent.ADD_ITEM,
        channel=payload.channel,
        language_mix=payload.language_mix,
        lines=[
            OrderLineItem(
                product_id=line.product_id,
                # Names/prices are placeholders; the gate and persistence
                # service restamp them from the live catalog.
                matched_name="pending",
                quantity=line.quantity,
                unit="pcs",
                unit_price=0,
                raw_mention=line.raw_mention,
                note=line.note,
            )
            for line in payload.lines
        ],
    )

    gate = await validate_draft_order(db, draft)
    if not gate.valid or gate.order is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "code": "validation_failed",
                "errors": [error.model_dump(mode="json") for error in gate.errors],
            },
        )

    confirmed = order_persistence_service.unsigned_confirmed_order(gate.order.model_dump(mode="json"))

    try:
        persisted = await order_persistence_service.persist_confirmed_order(
            db,
            order=confirmed,
            store_id=payload.store_id,
            customer_id=customer_id,
            customer_name=_customer_name_for(user),
            payment_method=payload.payment_method,
        )
    except order_persistence_service.InsufficientStockError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "insufficient_stock", "shortages": exc.shortages},
        ) from exc
    except order_persistence_service.HmacSecretMissingError as exc:
        # Configuration error: never echo the secret or its expected value.
        logger.error("order signing is not configured: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "order_signing_unavailable"},
        ) from exc
    except order_persistence_service.OrderPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": exc.code, "message": str(exc)},
        ) from exc

    stored = await _load_order(db, persisted.order_id)
    if stored is None:  # defensive: commit succeeded but the row is unreadable
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "order_persistence_inconsistent"},
        )
    return _order_response(stored)


@router.get("", response_model=OrderListResponse)
async def list_orders(
    store_id: uuid.UUID = Query(..., description="Store whose orders should be listed"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    user: AuthenticatedUser = Depends(require_roles(*ORDER_ROLES)),
) -> OrderListResponse:
    stmt = (
        select(Order)
        .options(selectinload(Order.line_items), selectinload(Order.customer))
        .where(Order.store_id == store_id, Order.confirmed.is_(True))
    )
    if user.role != "owner":
        stmt = stmt.where(Order.customer_id == _customer_id_for(user, store_id))

    stmt = stmt.order_by(Order.created_at.desc()).limit(limit).offset(offset)
    orders = (await db.execute(stmt)).scalars().all()
    return OrderListResponse(
        orders=[_order_summary(order) for order in orders],
        count=len(orders),
    )


@router.get("/{order_id}", response_model=OrderResponse)
async def get_order(
    order_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: AuthenticatedUser = Depends(require_roles(*ORDER_ROLES)),
) -> OrderResponse:
    order = await _load_order(db, order_id)
    if order is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")

    # Customers must not be able to probe other people's order ids.
    if user.role != "owner" and order.customer_id != _customer_id_for(user, order.store_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")

    return _order_response(order)

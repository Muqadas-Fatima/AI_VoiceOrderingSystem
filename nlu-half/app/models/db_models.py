"""
ORM models for the tables the NLU/grounding half actually touches.

Store and Product are the catalog/grounding tables. Customer, Order and
OrderLineItemRecord were added for M1 Tasks 4 and 6 so a confirmed order can
be persisted and stock decremented atomically; the schemas mirror
``db/init/01_schema.sql`` (M3) and ``sql/full_schema.sql`` exactly, so there
is no second source of truth.

TDD §3.2 (Product), §9.1 (store_id FK throughout, single-store-per-record
per the Foundation Plan §10 decision to not speculatively add multi-tenancy).
"""
import uuid
from datetime import datetime, UTC
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.database import Base

settings = get_settings()


class Store(Base):
    __tablename__ = "stores"

    store_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Karachi", nullable=False)

    # Per-store tunable RAG thresholds — Foundation Plan §10: "implemented
    # as a tunable per-store config value, not a hardcoded constant."
    # NULL means "fall back to the process-wide default in Settings".
    rag_similarity_floor: Mapped[float | None] = mapped_column(Numeric(4, 3), nullable=True)
    rag_auto_accept_threshold: Mapped[float | None] = mapped_column(Numeric(4, 3), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    products: Mapped[list["Product"]] = relationship(back_populates="store")


class Product(Base):
    """TDD §3.2 Product — catalog entry with bilingual name fields and
    the embedding vector RAG retrieval queries against (TDD §2.4)."""

    __tablename__ = "products"

    product_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    store_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("stores.store_id"), nullable=False, index=True)

    name_en: Mapped[str] = mapped_column(String(255), nullable=False)
    name_ur: Mapped[str | None] = mapped_column(String(255), nullable=True)
    name_roman_ur: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # Additional free-text aliases (e.g. "chawal", "basmati") folded into
    # the embedding input at index time — see rag_service.build_embedding_text.
    aliases: Mapped[str | None] = mapped_column(Text, nullable=True)

    unit: Mapped[str] = mapped_column(String(32), nullable=False)  # kg, pcs, dozen, litre, ...
    price: Mapped[float] = mapped_column(Numeric(10, 2), nullable=False)
    in_stock_qty: Mapped[float] = mapped_column(Numeric(10, 2), nullable=False, default=0)
    max_order_qty: Mapped[float | None] = mapped_column(Numeric(10, 2), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    # BGE-Small-EN-v1.5 is 384-dim — TDD §2.4, §14.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(384), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC)
    )

    store: Mapped["Store"] = relationship(back_populates="products")


class Customer(Base):
    """Customer/khata record (TDD §3.3, §3.5).

    There is no Cognito ``sub`` column in the shared schema, so the backend
    derives a stable ``customer_id = UUID5(store_id + sub)`` and uses the
    32-char compact UUID as the required phone placeholder until the profile
    flow collects a real E.164 number.
    """

    __tablename__ = "customers"
    __table_args__ = (UniqueConstraint("store_id", "phone_number", name="uq_store_customer_phone"),)

    customer_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    store_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("stores.store_id", ondelete="CASCADE"), nullable=False, index=True
    )
    phone_number: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    preferred_language: Mapped[str] = mapped_column(String(16), nullable=False, default="ur")
    khata_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    khata_credit_limit: Mapped[Decimal] = mapped_column(Numeric(10, 2), default=Decimal("10000.00"))
    current_balance: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False, default=Decimal("0.00"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class Order(Base):
    """Confirmed-order header (TDD §3.4, §8.1)."""

    __tablename__ = "orders"

    order_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    store_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("stores.store_id"), nullable=False, index=True
    )
    customer_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("customers.customer_id"), nullable=True, index=True
    )
    stage: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING_VALIDATION")
    total_amount: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False, default=Decimal("0.00"))
    payment_method: Mapped[str | None] = mapped_column(String(32), nullable=True)
    confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    hmac_signature: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC)
    )

    line_items: Mapped[list["OrderLineItemRecord"]] = relationship(
        back_populates="order", cascade="all, delete-orphan"
    )
    customer: Mapped["Customer | None"] = relationship()


class OrderLineItemRecord(Base):
    """Persisted order line (TDD §3.4).

    Named ``...Record`` to avoid colliding with the Pydantic ``OrderLineItem``
    contract in ``app.schemas.order``.
    """

    __tablename__ = "order_line_items"
    __table_args__ = (
        CheckConstraint("quantity > 0 AND quantity <= 500", name="ck_order_line_quantity_range"),
    )

    order_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("orders.order_id", ondelete="CASCADE"), primary_key=True
    )
    line_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    product_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("products.product_id"), nullable=False
    )
    matched_name: Mapped[str] = mapped_column(String(255), nullable=False)
    raw_mention: Mapped[str] = mapped_column(String(255), nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    unit: Mapped[str] = mapped_column(String(32), nullable=False)
    unit_price: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    confidence: Mapped[Decimal] = mapped_column(Numeric(4, 3), nullable=False)

    order: Mapped["Order"] = relationship(back_populates="line_items")

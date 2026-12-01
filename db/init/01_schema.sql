-- =====================================================================
-- RetailSpeak AI — Comprehensive Database Schema (TDD §3 & §13.1)
-- Covers both NLU/Grounding Half and Fulfillment/Khata Half
-- Engine: PostgreSQL 15+ with pgvector and uuid-ossp
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ---------------------------------------------------------------------
-- 1. STORES & CONFIGURATION (TDD §3.1)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS stores (
    store_id                    UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name                        VARCHAR(255) NOT NULL,
    address                     TEXT,
    phone                       VARCHAR(32),
    timezone                    VARCHAR(64) NOT NULL DEFAULT 'Asia/Karachi',
    rag_similarity_floor        NUMERIC(4,3) DEFAULT 0.720,
    rag_auto_accept_threshold   NUMERIC(4,3) DEFAULT 0.850,
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- 2. PRODUCTS & RAG EMBEDDINGS (TDD §3.2)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS products (
    product_id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    store_id            UUID NOT NULL REFERENCES stores(store_id) ON DELETE CASCADE,
    name_en             VARCHAR(255) NOT NULL,
    name_ur             VARCHAR(255),
    name_roman_ur       VARCHAR(255),
    aliases             TEXT,
    category            VARCHAR(64) NOT NULL DEFAULT 'general',
    unit                VARCHAR(32) NOT NULL DEFAULT 'pcs',
    price               NUMERIC(10,2) NOT NULL CHECK (price >= 0),
    in_stock_qty        NUMERIC(10,2) NOT NULL DEFAULT 0 CHECK (in_stock_qty >= 0),
    low_stock_threshold NUMERIC(10,2) NOT NULL DEFAULT 5 CHECK (low_stock_threshold >= 0),
    max_order_qty       NUMERIC(10,2) DEFAULT 50,
    is_active           BOOLEAN NOT NULL DEFAULT true,
    image_url           TEXT,
    embedding           VECTOR(384),  -- BAAI/bge-small-en-v1.5
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_products_store_id ON products(store_id);
CREATE INDEX IF NOT EXISTS idx_products_active ON products(store_id, is_active);

CREATE INDEX IF NOT EXISTS idx_products_embedding
    ON products USING hnsw (embedding vector_cosine_ops);

-- ---------------------------------------------------------------------
-- 3. CUSTOMERS & KHATA LEDGER (TDD §3.3, §3.5)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS customers (
    customer_id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    store_id            UUID NOT NULL REFERENCES stores(store_id) ON DELETE CASCADE,
    phone_number        VARCHAR(32) NOT NULL, -- E.164 (+923001234567)
    name                VARCHAR(255),
    preferred_language  VARCHAR(16) NOT NULL DEFAULT 'ur',
    khata_enabled       BOOLEAN NOT NULL DEFAULT false,
    khata_credit_limit  NUMERIC(10,2) DEFAULT 10000.00,
    current_balance     NUMERIC(10,2) NOT NULL DEFAULT 0.00,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_store_customer_phone UNIQUE (store_id, phone_number)
);

CREATE TABLE IF NOT EXISTS customer_addresses (
    address_id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id         UUID NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    label               VARCHAR(64) DEFAULT 'Home',
    address_line        TEXT NOT NULL,
    latitude            DOUBLE PRECISION,
    longitude           DOUBLE PRECISION,
    is_default          BOOLEAN DEFAULT true
);

CREATE TABLE IF NOT EXISTS khata_entries (
    entry_id                UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    customer_id             UUID NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    store_id                UUID NOT NULL REFERENCES stores(store_id) ON DELETE CASCADE,
    order_id                UUID,
    entry_type              VARCHAR(32) NOT NULL, -- 'credit_sale', 'repayment', 'adjustment'
    amount                  NUMERIC(10,2) NOT NULL, -- Positive = owed increase, negative = repayment
    running_balance_after   NUMERIC(10,2) NOT NULL,
    note                    TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_by              VARCHAR(64) NOT NULL DEFAULT 'system'
);

CREATE INDEX IF NOT EXISTS idx_khata_customer ON khata_entries(customer_id, created_at DESC);

-- ---------------------------------------------------------------------
-- 4. ORDERS & HMAC SIGNED LINES (TDD §3.4, §8.1)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS orders (
    order_id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    session_id          UUID NOT NULL,
    store_id            UUID NOT NULL REFERENCES stores(store_id),
    customer_id         UUID REFERENCES customers(customer_id),
    stage               VARCHAR(32) NOT NULL DEFAULT 'PENDING_VALIDATION',
    total_amount        NUMERIC(10,2) NOT NULL DEFAULT 0.00,
    payment_method      VARCHAR(32), -- 'cod', 'khata', 'gateway'
    confirmed           BOOLEAN NOT NULL DEFAULT false,
    confirmed_at        TIMESTAMPTZ,
    hmac_signature      VARCHAR(128), -- Tamper-proof validation seal
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS order_line_items (
    line_id             VARCHAR(64) NOT NULL,
    order_id            UUID NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    product_id          UUID NOT NULL REFERENCES products(product_id),
    matched_name        VARCHAR(255) NOT NULL,
    raw_mention         VARCHAR(255) NOT NULL,
    quantity            NUMERIC(10,2) NOT NULL CHECK (quantity > 0 AND quantity <= 500),
    unit                VARCHAR(32) NOT NULL,
    unit_price          NUMERIC(10,2) NOT NULL,
    confidence          NUMERIC(4,3) NOT NULL,
    PRIMARY KEY (order_id, line_id)
);

-- ---------------------------------------------------------------------
-- 5. INVENTORY RESERVATIONS & LOCKS (TDD §3.6)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS inventory_reservations (
    reservation_id      UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    store_id            UUID NOT NULL REFERENCES stores(store_id),
    order_id            UUID NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    product_id          UUID NOT NULL REFERENCES products(product_id),
    quantity            NUMERIC(10,2) NOT NULL,
    expires_at          TIMESTAMPTZ NOT NULL,
    status              VARCHAR(32) NOT NULL DEFAULT 'HELD', -- 'HELD', 'COMMITTED', 'RELEASED'
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_inv_res_status ON inventory_reservations(store_id, status);

-- ---------------------------------------------------------------------
-- 6. SUPPLIER & PURCHASE ORDERS (TDD §3.8)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS purchase_orders (
    po_id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    store_id            UUID NOT NULL REFERENCES stores(store_id),
    supplier_name       VARCHAR(255) NOT NULL,
    product_id          UUID NOT NULL REFERENCES products(product_id),
    reorder_quantity    NUMERIC(10,2) NOT NULL,
    status              VARCHAR(32) NOT NULL DEFAULT 'PENDING_APPROVAL', -- 'PENDING_APPROVAL', 'APPROVED', 'REJECTED', 'FULFILLED'
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    approved_at         TIMESTAMPTZ
);

-- ---------------------------------------------------------------------
-- 7. RIDERS & DISPATCH (TDD §3.7)
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS riders (
    rider_id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    store_id            UUID NOT NULL REFERENCES stores(store_id),
    name                VARCHAR(255) NOT NULL,
    phone               VARCHAR(32) NOT NULL,
    is_available        BOOLEAN NOT NULL DEFAULT true,
    current_lat         DOUBLE PRECISION,
    current_lng         DOUBLE PRECISION,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS delivery_assignments (
    assignment_id       UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    order_id            UUID NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    rider_id            UUID NOT NULL REFERENCES riders(rider_id),
    status              VARCHAR(32) NOT NULL DEFAULT 'ASSIGNED', -- 'ASSIGNED', 'PICKED_UP', 'DELIVERED', 'FAILED'
    assigned_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    delivered_at        TIMESTAMPTZ
);

-- ---------------------------------------------------------------------
-- Seed: first 35 catalog products and first 3 customers
-- Column names match seed_catalog.py (in_stock_qty, current_balance).
-- Embeddings stay NULL here; backfill_embeddings.py fills them later.
-- ---------------------------------------------------------------------
INSERT INTO stores (store_id, name, address, phone, timezone)
VALUES ('11111111-1111-1111-1111-111111111111', 'Al-Madina Super Store & Kiryana', 'Main Bazar, Gulberg, Lahore', '+924235881234', 'Asia/Karachi');

INSERT INTO products (product_id, store_id, name_en, name_ur, name_roman_ur, aliases, category, unit, price, in_stock_qty, low_stock_threshold, max_order_qty, is_active)
VALUES
    ('dd7f1869-3171-593a-99c7-5f536892c1c2', '11111111-1111-1111-1111-111111111111', 'Fauji Atta 10kg', NULL, 'fauji atta 10 kilo', 'fauji ata, atta bori, 10kg atta, aata', 'Flour', 'bag', 1450, 40, 10, 10, true),
    ('e64df890-2f90-5c41-8f81-b4c278121720', '11111111-1111-1111-1111-111111111111', 'Fauji Atta 5kg', NULL, 'fauji atta 5 kilo', 'fauji ata 5kg, 5kg atta', 'Flour', 'bag', 740, 40, 10, 10, true),
    ('c19e0ede-40fa-5227-adfa-e176a7c7fe1d', '11111111-1111-1111-1111-111111111111', 'Sunridge Atta 10kg', NULL, 'sunridge atta', 'sunridge ata, atta bori', 'Flour', 'bag', 1420, 30, 8, 10, true),
    ('a9eb0046-7a61-5b8d-9a8e-2e0dbcca04c5', '11111111-1111-1111-1111-111111111111', 'Chakki Atta (loose)', NULL, 'chakki atta khula', 'atta, ata, gandum ka atta, loose atta', 'Flour', 'kg', 135, 300, 50, 50, true),
    ('2a7f5312-7277-5666-94ab-6c8a01b90ba5', '11111111-1111-1111-1111-111111111111', 'Maida 1kg', NULL, 'maida', 'fine maida, samosa maida, white flour', 'Flour', 'kg', 160, 60, 15, 50, true),
    ('388525fa-07d4-565d-a47b-361f8c39bc49', '11111111-1111-1111-1111-111111111111', 'Besan 1kg', NULL, 'besan', 'gram flour, pakora besan', 'Flour', 'kg', 330, 50, 10, 50, true),
    ('f6615800-c44e-5776-8795-9b060ffdc402', '11111111-1111-1111-1111-111111111111', 'Sooji 1kg', NULL, 'suji sooji', 'semolina, halwa suji', 'Flour', 'kg', 190, 40, 10, 50, true),
    ('0178dd6d-ac22-5c3c-acd7-dc1c5d3e9c23', '11111111-1111-1111-1111-111111111111', 'Guard Basmati Rice 1kg', NULL, 'guard chawal', 'guard rice, basmati, super kernel', 'Rice', 'kg', 380, 100, 20, 50, true),
    ('4444897f-a688-5c3c-af46-ce2745e0a794', '11111111-1111-1111-1111-111111111111', 'Guard Basmati Rice 5kg', NULL, 'guard chawal 5 kilo', 'rice bag, 5kg rice, family pack chawal', 'Rice', 'bag', 1850, 30, 8, 10, true),
    ('b5b0a1e8-19fb-54e8-95b1-212c07ea2b23', '11111111-1111-1111-1111-111111111111', 'Falak Sella Rice 1kg', NULL, 'falak sela chawal', 'sella rice, sela, biryani chawal', 'Rice', 'kg', 340, 80, 20, 50, true),
    ('cafcbb4c-99a4-5ef4-ba13-c209256cb4c5', '11111111-1111-1111-1111-111111111111', 'Irri-6 Rice (loose)', NULL, 'chawal khula', 'rice, chawal, mota chawal', 'Rice', 'kg', 210, 150, 30, 50, true),
    ('752ac5f5-47ec-5262-92c9-6c6249d0a4dd', '11111111-1111-1111-1111-111111111111', 'Sugar (loose)', NULL, 'cheeni khuli', 'sugar, chini, cheeni', 'Essentials', 'kg', 165, 300, 50, 50, true),
    ('92ffb4b9-58d1-5ea2-b67f-b2ed899296a5', '11111111-1111-1111-1111-111111111111', 'Sugar 1kg Packet', NULL, 'cheeni packet', 'sugar packet, chini 1kg', 'Essentials', 'packet', 170, 100, 20, 24, true),
    ('28e186de-31d9-574f-b3d9-b648f16416e7', '11111111-1111-1111-1111-111111111111', 'National Iodized Salt 800g', NULL, 'national namak', 'salt, namak, iodized salt', 'Essentials', 'packet', 60, 120, 25, 24, true),
    ('cf259b93-d1af-5138-9cee-daf68d730c3d', '11111111-1111-1111-1111-111111111111', 'Dalda Banaspati Ghee 1kg', NULL, 'dalda ghee', 'ghee, banaspati, dalda packet', 'Oil & Ghee', 'packet', 590, 80, 15, 24, true),
    ('3a309270-18cb-52ed-97b8-f5719e93cd4f', '11111111-1111-1111-1111-111111111111', 'Dalda Banaspati Ghee 5kg Tin', NULL, 'dalda ghee 5 kilo dabba', 'ghee tin, ghee dabba, 5kg ghee', 'Oil & Ghee', 'tin', 2850, 25, 5, 5, true),
    ('a2e527fd-b0e1-530b-b8a8-3b5ded57c83e', '11111111-1111-1111-1111-111111111111', 'Soya Supreme Banaspati 1kg', NULL, 'soya supreme ghee', 'soya supreme, ghee', 'Oil & Ghee', 'packet', 570, 60, 12, 24, true),
    ('c05e8e7f-a00e-5a9b-9718-df7c8e1ce0c3', '11111111-1111-1111-1111-111111111111', 'Habib Cooking Oil 1L', NULL, 'habib tail', 'habib oil, cooking oil, tail', 'Oil & Ghee', 'packet', 560, 80, 15, 24, true),
    ('60c79a8d-ee11-5b8a-9860-95cf099779aa', '11111111-1111-1111-1111-111111111111', 'Eva Cooking Oil 1L', NULL, 'eva tail', 'eva oil, cooking oil', 'Oil & Ghee', 'packet', 550, 60, 12, 24, true),
    ('a13574ce-93f9-51f3-bee2-1a1a94cb1aad', '11111111-1111-1111-1111-111111111111', 'Sufi Cooking Oil 1L', NULL, 'sufi tail', 'sufi oil, cooking oil', 'Oil & Ghee', 'packet', 555, 60, 12, 24, true),
    ('49ee2309-1f22-5fa2-a3d8-6a0b43d48664', '11111111-1111-1111-1111-111111111111', 'Nestle MilkPak 1L', NULL, 'nestle milk pak 1 litre', 'nestle milk, milkpak, milk pack, nestle doodh, dabba doodh', 'Dairy', 'pack', 335, 120, 24, 24, true),
    ('526a31b2-5307-5bb2-9079-734fdf47f0f3', '11111111-1111-1111-1111-111111111111', 'Nestle MilkPak 500ml', NULL, 'nestle milk pak aadha litre', 'nestle milk small, milkpak 500, nestle milk 500ml', 'Dairy', 'pack', 175, 80, 20, 24, true),
    ('4b64a27b-3e40-5e64-9909-c0e2cfefad02', '11111111-1111-1111-1111-111111111111', 'Olper''s Milk 1L', NULL, 'olpers doodh', 'olpers milk, olper milk, dabba doodh', 'Dairy', 'pack', 345, 100, 24, 24, true),
    ('559edc18-f06c-585c-bb68-6098f826452b', '11111111-1111-1111-1111-111111111111', 'Olper''s Milk 500ml', NULL, 'olpers doodh 500', 'olpers small, olper milk 500ml', 'Dairy', 'pack', 180, 60, 15, 24, true),
    ('ea1fa3bb-d69a-5586-a210-49f281ec0794', '11111111-1111-1111-1111-111111111111', 'Dahi (loose)', NULL, 'dahi', 'yogurt, curd, dahi khula', 'Dairy', 'kg', 280, 30, 8, 50, true),
    ('5d8bbe0a-d491-5748-9062-c18343565499', '11111111-1111-1111-1111-111111111111', 'Nurpur Butter 200g', NULL, 'nurpur makhan', 'butter, makhan', 'Dairy', 'packet', 420, 30, 8, 24, true),
    ('28402f14-f062-5c88-ad63-d28389940c5d', '11111111-1111-1111-1111-111111111111', 'Eggs Dozen', NULL, 'anday dozen', 'anda, andey, eggs, 12 anday', 'Dairy', 'dozen', 380, 60, 12, 10, true),
    ('4813ef71-8e2d-5814-812b-2e69fd2ebeb6', '11111111-1111-1111-1111-111111111111', 'Egg (single)', NULL, 'anda ek', 'single egg, ek anda', 'Dairy', 'pcs', 33, 120, 24, 48, true),
    ('ba3cdf74-b496-5003-bf82-43600a3c2354', '11111111-1111-1111-1111-111111111111', 'Dawn Bread Large', NULL, 'dawn double roti', 'bread, double roti, dawn bread', 'Bakery', 'pcs', 150, 30, 8, 48, true),
    ('17e2c47a-1638-5838-89a9-57a2ed442c55', '11111111-1111-1111-1111-111111111111', 'Bread Small', NULL, 'chhoti double roti', 'small bread, roti', 'Bakery', 'pcs', 90, 30, 8, 48, true),
    ('c2a08a21-c45b-59b9-a558-f194ffc7c38a', '11111111-1111-1111-1111-111111111111', 'Tapal Danedar Tea 430g', NULL, 'tapal danedar chai', 'tapal, danedar, chai patti, chai', 'Tea', 'packet', 960, 50, 10, 24, true),
    ('bb0b8169-7dee-5154-a744-e658d6bfb9a6', '11111111-1111-1111-1111-111111111111', 'Lipton Yellow Label Tea 430g', NULL, 'lipton chai', 'lipton tea, yellow label, lipton, chai', 'Tea', 'packet', 980, 45, 10, 24, true),
    ('1b99d97e-09d3-5c8b-ae85-6084e9968ffb', '11111111-1111-1111-1111-111111111111', 'Vital Tea 430g', NULL, 'vital chai', 'vital tea, vital, chai', 'Tea', 'packet', 900, 40, 10, 24, true),
    ('403e7453-cd7f-5058-8ae4-005272908701', '11111111-1111-1111-1111-111111111111', 'Supreme Tea 430g', NULL, 'supreme chai', 'supreme tea, chai', 'Tea', 'packet', 920, 30, 8, 24, true),
    ('6c40457b-7a4a-54d2-be51-67682f409590', '11111111-1111-1111-1111-111111111111', 'Lipton Tea Sachet', NULL, 'lipton chai sachet', 'lipton sachet, tea sachet', 'Tea', 'pcs', 20, 200, 40, 48, true);

INSERT INTO customers (customer_id, store_id, phone_number, name, preferred_language, khata_enabled, khata_credit_limit, current_balance)
VALUES
    ('40633dba-400a-53ef-9d00-ceb78e472f8d', '11111111-1111-1111-1111-111111111111', '+923000000001', 'Muhammad Tariq', 'ur', true, 15000, 2350),
    ('e862790d-ee45-5900-9d70-e0538a3210fe', '11111111-1111-1111-1111-111111111111', '+923000000002', 'Fatima Bibi', 'ur', true, 10000, 850),
    ('ab6f2c08-c3d8-51af-88b8-662e42534500', '11111111-1111-1111-1111-111111111111', '+923000000003', 'Usman Ali', 'en', false, 0, 0);

INSERT INTO customer_addresses (address_id, customer_id, label, address_line, latitude, longitude, is_default)
VALUES
    ('ca879935-c873-55d8-85dc-24c8ae6ee774', '40633dba-400a-53ef-9d00-ceb78e472f8d', 'Home', 'House 14-B, Street 3, Gulberg II, Lahore', 31.5204, 74.3587, true),
    ('4b039228-b095-5a0e-b764-cc006cc61cf1', 'e862790d-ee45-5900-9d70-e0538a3210fe', 'Home', 'Flat 302, Al-Rehman Heights, Gulberg III, Lahore', 31.516, 74.35, true),
    ('eb971162-f67f-59fc-b8b9-a4417c8c7577', 'ab6f2c08-c3d8-51af-88b8-662e42534500', 'Home', 'House 78, Block F, Model Town, Lahore', 31.483, 74.327, true);

INSERT INTO khata_entries (entry_id, customer_id, store_id, entry_type, amount, running_balance_after, note, created_by)
VALUES
    ('a68c5d2f-a07e-51c8-a352-f2d94f9aabf0', '40633dba-400a-53ef-9d00-ceb78e472f8d', '11111111-1111-1111-1111-111111111111', 'adjustment', 2350, 2350, 'Opening balance from paper register', 'owner:manual'),
    ('12052e09-7c63-5eb2-a1b0-963134aef703', 'e862790d-ee45-5900-9d70-e0538a3210fe', '11111111-1111-1111-1111-111111111111', 'adjustment', 850, 850, 'Opening balance from paper register', 'owner:manual');

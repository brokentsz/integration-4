"""Idempotent schema migrations executed at startup.

``Base.metadata.create_all`` creates missing tables but never alters an
existing one, so columns added in later practices are applied here.
The same statements are kept in ``migrations/*.sql`` for manual use.
"""

import logging

from sqlalchemy import text

from .database import Base, engine

logger = logging.getLogger("migrations")

STATEMENTS = [
    # Practice 3: order status (pending -> priced / failed)
    """
    DO $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_name = 'orders' AND column_name = 'status'
        ) THEN
            ALTER TABLE orders
                ADD COLUMN status VARCHAR(16) NOT NULL DEFAULT 'pending';
            UPDATE orders
               SET status = CASE WHEN predicted_price IS NULL
                                 THEN 'failed' ELSE 'priced' END;
        END IF;
    END $$;
    """,
    # Practice 4: model version that priced the order
    "ALTER TABLE orders ADD COLUMN IF NOT EXISTS model_version VARCHAR(32);",
]


def run_migrations() -> None:
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        # Serialise concurrent starters (orders-api and the worker).
        conn.execute(text("SELECT pg_advisory_xact_lock(424242)"))
        for stmt in STATEMENTS:
            conn.execute(text(stmt))
    logger.info("schema is up to date")

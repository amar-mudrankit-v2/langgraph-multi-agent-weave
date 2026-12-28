"""Unit tests: the sample data, with a fake connection that records inserts."""

from contextlib import asynccontextmanager
from datetime import date, timedelta

import pytest

from postgresql_schema import PostgreSQLSchemaManager


class RecordingCursor:
    def __init__(self, conn):
        self.conn = conn

    async def executemany(self, query, rows):
        table = query.split("INSERT INTO")[1].split()[0]
        self.conn.inserted[table] = list(rows)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class RecordingConnection:
    def __init__(self, existing_customers=0):
        self.existing_customers = existing_customers
        self.inserted = {}

    async def execute(self, query, params=None):
        conn = self

        class Cursor:
            description = True

            async def fetchall(self):
                return [{"n": conn.existing_customers}]

        return Cursor()

    def cursor(self):
        return RecordingCursor(self)

    @asynccontextmanager
    async def transaction(self):
        yield


async def seeded(existing_customers=0):
    manager = PostgreSQLSchemaManager()
    manager.conn = RecordingConnection(existing_customers)
    await manager.insert_test_data()
    return manager.conn.inserted


async def test_sample_data_sizes(clean_db_env):
    inserted = await seeded()
    assert {table: len(rows) for table, rows in inserted.items()} == {"customers": 5, "inventory": 10, "orders": 12}


async def test_order_dates_are_fixed_not_relative_to_today(clean_db_env):
    orders = {row[0]: row for row in (await seeded())["orders"]}
    base = date(2024, 6, 1)

    # (order_id, ..., order_date, delivery_date, ...) at positions 7 and 8
    assert orders["ORD-2024-001"][7] == (base + timedelta(days=1)).isoformat()
    assert orders["ORD-2024-001"][8] == (base + timedelta(days=5)).isoformat()
    # The cancelled order has no delivery date
    assert orders["ORD-2024-008"][8] is None


async def test_seed_base_date_can_be_changed(clean_db_env):
    clean_db_env.setenv("SEED_BASE_DATE", "2025-01-01")
    orders = {row[0]: row for row in (await seeded())["orders"]}
    assert orders["ORD-2024-001"][7] == "2025-01-02"


async def test_existing_data_is_left_alone(clean_db_env):
    assert await seeded(existing_customers=5) == {}


async def test_every_order_points_at_known_customer_and_product(clean_db_env):
    inserted = await seeded()
    customers = {row[0] for row in inserted["customers"]}
    products = {row[0]: row[1] for row in inserted["inventory"]}
    for order in inserted["orders"]:
        assert order[1] in customers, order[0]
        assert products[order[2]] == order[3], order[0]
        # total = quantity x unit price
        assert order[11] == pytest.approx(order[9] * order[10]), order[0]

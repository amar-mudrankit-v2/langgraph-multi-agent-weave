"""
SQLite backend for the order management agent.

Replaces Aurora PostgreSQL (RDS Data API) for local runs and evals. The
executor keeps the PostgreSQL executor's interface and its SQL, so the agent's
tools are unchanged. The seed data matches postgresql_schema.py, except that
order dates are fixed (SEED_BASE_DATE) instead of relative to today, so
answers are the same on every run.
"""

import logging
import os
import re
import time
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import aiosqlite

from postgresql_tools import DatabaseConnectionError, PostgreSQLQueryExecutor
from shared.models import DatabaseResult
from sqlite_session_saver import data_dir

logger = logging.getLogger(__name__)

DB_FILENAME = "orders.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    first_name TEXT NOT NULL,
    last_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    phone TEXT,
    address TEXT,
    city TEXT,
    state TEXT,
    zip_code TEXT,
    created_date TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    in_stock BOOLEAN NOT NULL,
    reorder_threshold INTEGER DEFAULT 10,
    reorder_quantity INTEGER DEFAULT 50,
    last_restock_date TEXT,
    price_per_unit REAL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    product_name TEXT NOT NULL,
    order_status TEXT NOT NULL,
    shipping_status TEXT,
    return_exchange_status TEXT,
    order_date TEXT NOT NULL,
    delivery_date TEXT,
    quantity INTEGER DEFAULT 1,
    price_per_unit REAL,
    total_amount REAL
);
CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status);
CREATE INDEX IF NOT EXISTS idx_inventory_category ON inventory(category);
"""

CUSTOMERS = [
    ("cust001", "John", "Smith", "john.smith@email.com", "555-0123", "123 Main St", "New York", "NY", "10001", "2024-01-15"),
    ("cust002", "Sarah", "Johnson", "sarah.j@email.com", "555-0456", "456 Oak Ave", "Los Angeles", "CA", "90210", "2024-02-20"),
    ("cust003", "Mike", "Chen", "mike.chen@email.com", "555-0789", "789 Pine Rd", "Chicago", "IL", "60601", "2024-03-10"),
    ("cust004", "Emma", "Davis", "emma.d@email.com", "555-0321", "321 Elm St", "Miami", "FL", "33101", "2024-04-05"),
    ("cust005", "Alex", "Wilson", "alex.w@email.com", "555-0654", "654 Maple Dr", "Seattle", "WA", "98101", "2024-05-12"),
]

INVENTORY = [
    ("HD001", "ZenSound Wireless Headphones", "headphones", 25, True, 10, 50, "2024-06-15", 149.99),
    ("HD002", "AudioMax Pro Headphones", "headphones", 18, True, 8, 40, "2024-06-20", 199.99),
    ("HD003", "BassBoost Gaming Headset", "headphones", 3, False, 5, 30, "2024-05-25", 89.99),
    ("SW001", "VitaFit Smartwatch", "watch", 15, True, 5, 30, "2024-06-20", 299.99),
    ("SW002", "TechTime Pro Watch", "watch", 8, True, 3, 20, "2024-06-10", 399.99),
    ("SP001", "FitTrack Wireless Speaker", "speaker", 22, True, 8, 35, "2024-06-25", 79.99),
    ("SP002", "SoundWave Bluetooth Speaker", "speaker", 0, False, 5, 25, "2024-05-15", 129.99),
    ("CH001", "QuickCharge Wireless Charger", "charger", 35, True, 15, 60, "2024-06-30", 39.99),
    ("PH001", "TechPhone Pro Max", "phone", 12, True, 5, 25, "2024-06-18", 899.99),
    ("TB001", "WorkTab Pro Tablet", "tablet", 7, True, 3, 15, "2024-06-12", 549.99),
]

# (order_id, customer_id, product_id, product_name, order_status, shipping_status,
#  return_exchange_status, order day offset, delivery day offset, quantity, price, total)
# Offsets are days after SEED_BASE_DATE, the same offsets as the upstream seed.
ORDERS = [
    ("ORD-2024-001", "cust001", "HD001", "ZenSound Wireless Headphones", "processing", "preparing", None, 1, 5, 1, 149.99, 149.99),
    ("ORD-2024-002", "cust001", "SW001", "VitaFit Smartwatch", "shipped", "in_transit", None, 3, 7, 1, 299.99, 299.99),
    ("ORD-2024-003", "cust001", "CH001", "QuickCharge Wireless Charger", "delivered", "delivered", None, 10, 12, 2, 39.99, 79.98),
    ("ORD-2024-004", "cust002", "HD002", "AudioMax Pro Headphones", "delivered", "delivered", "return_requested", 5, 8, 1, 199.99, 199.99),
    ("ORD-2024-005", "cust002", "SP001", "FitTrack Wireless Speaker", "shipped", "in_transit", None, 15, 18, 1, 79.99, 79.99),
    ("ORD-2024-006", "cust003", "PH001", "TechPhone Pro Max", "processing", "preparing", None, 12, 16, 1, 899.99, 899.99),
    ("ORD-2024-007", "cust003", "TB001", "WorkTab Pro Tablet", "delivered", "delivered", "exchange_completed", 8, 11, 1, 549.99, 549.99),
    ("ORD-2024-008", "cust004", "HD003", "BassBoost Gaming Headset", "cancelled", "cancelled", None, 20, None, 1, 89.99, 89.99),
    ("ORD-2024-009", "cust004", "SW002", "TechTime Pro Watch", "shipped", "shipped", None, 22, 25, 1, 399.99, 399.99),
    ("ORD-2024-010", "cust005", "SP002", "SoundWave Bluetooth Speaker", "processing", "preparing", None, 25, 28, 1, 129.99, 129.99),
    ("ORD-2024-011", "cust005", "HD001", "ZenSound Wireless Headphones", "delivered", "delivered", None, 18, 21, 1, 149.99, 149.99),
    ("ORD-2024-012", "cust005", "CH001", "QuickCharge Wireless Charger", "processing", "preparing", None, 28, 31, 3, 39.99, 119.97),
]

DEFAULT_SEED_BASE_DATE = "2024-06-01"


def default_db_path() -> str:
    return str(data_dir() / DB_FILENAME)


def _order_rows(base: date) -> List[tuple]:
    def day(offset: Optional[int]) -> Optional[str]:
        return None if offset is None else (base + timedelta(days=offset)).isoformat()

    return [o[:7] + (day(o[7]), day(o[8])) + o[9:] for o in ORDERS]


class SQLiteQueryExecutor(PostgreSQLQueryExecutor):
    """Runs the PostgreSQL executor's queries against a local SQLite file."""

    def __init__(self, config_obj=None, db_path: Optional[str] = None):
        super().__init__(config_obj)
        self.db_path = db_path or default_db_path()
        self._conn: Optional[aiosqlite.Connection] = None

    async def initialize_pool(self):
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._test_connection()
        logger.info(f"SQLite order database ready: {self.db_path}")

    async def _test_connection(self):
        async with self._conn.execute("SELECT 1") as cursor:
            await cursor.fetchone()

    async def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> DatabaseResult:
        start_time = time.time()
        query = self._sanitize_query(query)
        if not self._conn:
            raise DatabaseConnectionError("Database not initialized. Call initialize_pool() first.")

        # The shared queries use PostgreSQL's ILIKE and :param1, :param2 ... in the
        # order the parameters dict was built. SQLite's LIKE is already
        # case-insensitive for ASCII, which is all this data holds.
        sql = re.sub(r"\bILIKE\b", "LIKE", query, flags=re.IGNORECASE)
        params = {f"param{i + 1}": value for i, value in enumerate((parameters or {}).values())}

        try:
            async with self._conn.execute(sql, params) as cursor:
                results = [dict(row) for row in await cursor.fetchall()]
            execution_time = time.time() - start_time
            logger.info(f"SQLite query executed in {execution_time:.3f}s, returned {len(results)} rows")
            return DatabaseResult(results=results, execution_time=execution_time, row_count=len(results), error=None)
        except Exception as e:
            error_msg = f"SQLite query execution failed: {e}"
            logger.error(error_msg)
            return DatabaseResult(results=[], execution_time=time.time() - start_time, row_count=0, error=error_msg)

    async def close_pool(self):
        if self._conn:
            await self._conn.close()
            self._conn = None

    async def get_pool_status(self) -> Dict[str, Any]:
        if not self._conn:
            return {"status": "not_initialized"}
        return {"status": "active", "connection_type": "sqlite", "database": self.db_path}


class SQLiteDatabaseInitializer:
    """Creates the schema and loads the seed data. Safe to run on every start."""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or default_db_path()

    async def initialize_database(self, include_test_data: bool = True) -> Dict[str, Any]:
        base = date.fromisoformat(os.getenv("SEED_BASE_DATE", DEFAULT_SEED_BASE_DATE))
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            if include_test_data:
                # INSERT OR REPLACE resets the seed rows on every start, so a
                # run always begins from the same data.
                await db.executemany("INSERT OR REPLACE INTO customers VALUES (?,?,?,?,?,?,?,?,?,?)", CUSTOMERS)
                await db.executemany("INSERT OR REPLACE INTO inventory VALUES (?,?,?,?,?,?,?,?,?)", INVENTORY)
                await db.executemany("INSERT OR REPLACE INTO orders VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", _order_rows(base))
            await db.commit()

            counts = {}
            for table in ("customers", "inventory", "orders"):
                async with db.execute(f"SELECT COUNT(*) FROM {table}") as cursor:
                    counts[table] = (await cursor.fetchone())[0]

        logger.info(f"SQLite order database initialized at {self.db_path}: {counts}")
        return {
            "schema_created": True,
            "test_data_inserted": include_test_data,
            "verification_passed": all(counts.values()),
            "verification_details": counts,
            "error": None,
        }

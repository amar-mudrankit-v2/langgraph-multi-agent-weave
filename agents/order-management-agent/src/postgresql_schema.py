"""
PostgreSQL schema management for the order management agent.

This module creates the order management tables and loads the sample data.
It connects with psycopg to the database set by the ORDER_DB_* settings.
"""

import logging
import os
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

import psycopg
from psycopg.rows import dict_row

from config import config

logger = logging.getLogger(__name__)

# Order dates in the sample data are fixed offsets from this date, so the
# answers the evals expect do not change from one day to the next.
DEFAULT_SEED_BASE_DATE = "2024-06-01"


class PostgreSQLSchemaError(Exception):
    """Raised when schema operations fail."""
    pass


class PostgreSQLSchemaManager:
    """Manages PostgreSQL schema creation and sample data."""

    def __init__(self, config_obj=None):
        """
        Initialize the PostgreSQL schema manager.

        Args:
            config_obj: Configuration object with database settings
        """
        self.config = config_obj or config
        self.conn: Optional[psycopg.AsyncConnection] = None

    async def initialize(self):
        """Open a connection for schema work."""
        try:
            self.conn = await psycopg.AsyncConnection.connect(
                self.config.get_database_url(), autocommit=True, row_factory=dict_row
            )
        except Exception as e:
            raise PostgreSQLSchemaError(f"Could not connect to PostgreSQL: {e}") from e
        logger.info("PostgreSQL schema manager connected")

    async def close(self):
        """Close the schema connection."""
        if self.conn:
            await self.conn.close()
            self.conn = None

    async def create_schema(self) -> bool:
        """
        Create PostgreSQL tables with proper data types.
        This operation is idempotent - safe to run multiple times.

        Returns:
            True if schema was created successfully

        Raises:
            PostgreSQLSchemaError: If schema creation fails
        """
        try:
            if not self.conn:
                await self.initialize()

            logger.info("Creating PostgreSQL schema for order management...")
            await self._create_orders_table()
            await self._create_inventory_table()
            await self._create_customers_table()
            await self._create_indexes()
            logger.info("PostgreSQL schema created successfully")
            return True

        except Exception as e:
            error_msg = f"Failed to create PostgreSQL schema: {str(e)}"
            logger.error(error_msg)
            raise PostgreSQLSchemaError(error_msg) from e

    async def _execute_sql(self, sql: str, parameters: Optional[Any] = None) -> List[Dict[str, Any]]:
        """Execute SQL and return any rows as dictionaries."""
        cursor = await self.conn.execute(sql, parameters)
        return await cursor.fetchall() if cursor.description else []

    async def _count(self, table_name: str) -> int:
        rows = await self._execute_sql(f"SELECT COUNT(*) AS n FROM {table_name}")
        return rows[0]["n"]

    async def _create_orders_table(self) -> None:
        """Create the orders table with PostgreSQL-specific data types."""
        
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS orders (
            order_id VARCHAR(50) PRIMARY KEY,
            customer_id VARCHAR(50) NOT NULL,
            product_id VARCHAR(50) NOT NULL,
            product_name VARCHAR(255) NOT NULL,
            order_status VARCHAR(50) NOT NULL,
            shipping_status VARCHAR(50),
            return_exchange_status VARCHAR(50),
            order_date DATE NOT NULL,
            delivery_date DATE,
            quantity INTEGER DEFAULT 1,
            price_per_unit DECIMAL(10,2),
            total_amount DECIMAL(10,2),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        await self._execute_sql(create_table_sql)
        logger.debug("Orders table created/verified")
    
    async def _create_inventory_table(self) -> None:
        """Create the inventory table with PostgreSQL-specific data types."""
        
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS inventory (
            product_id VARCHAR(50) PRIMARY KEY,
            product_name VARCHAR(255) NOT NULL,
            category VARCHAR(100) NOT NULL,
            quantity INTEGER NOT NULL,
            in_stock BOOLEAN NOT NULL,
            reorder_threshold INTEGER DEFAULT 10,
            reorder_quantity INTEGER DEFAULT 50,
            last_restock_date DATE,
            price_per_unit DECIMAL(10,2),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        await self._execute_sql(create_table_sql)
        logger.debug("Inventory table created/verified")
    
    async def _create_customers_table(self) -> None:
        """Create the customers table with PostgreSQL-specific data types."""
        
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id VARCHAR(50) PRIMARY KEY,
            first_name VARCHAR(100) NOT NULL,
            last_name VARCHAR(100) NOT NULL,
            email VARCHAR(255) NOT NULL UNIQUE,
            phone VARCHAR(20),
            address TEXT,
            city VARCHAR(100),
            state VARCHAR(50),
            zip_code VARCHAR(20),
            created_date DATE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        
        await self._execute_sql(create_table_sql)
        logger.debug("Customers table created/verified")
    
    async def _create_indexes(self) -> None:
        """Create indexes for better query performance."""
        
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_orders_order_id ON orders(order_id)",
            "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(order_status)",
            "CREATE INDEX IF NOT EXISTS idx_orders_date ON orders(order_date)",
            "CREATE INDEX IF NOT EXISTS idx_inventory_category ON inventory(category)",
            "CREATE INDEX IF NOT EXISTS idx_inventory_in_stock ON inventory(in_stock)",
            "CREATE INDEX IF NOT EXISTS idx_customers_email ON customers(email)"
        ]
        
        for index_sql in indexes:
            await self._execute_sql(index_sql)
        
        logger.debug("Database indexes created/verified")
    
    async def insert_test_data(self) -> bool:
        """
        Insert sample test data for development and testing.
        This operation is idempotent - will not duplicate data.

        Returns:
            True if test data was inserted successfully

        Raises:
            PostgreSQLSchemaError: If data insertion fails
        """
        try:
            if not self.conn:
                await self.initialize()

            existing_customers = await self._count("customers")
            if existing_customers > 0:
                logger.info(f"Test data already exists ({existing_customers} customers found). Skipping insertion.")
                return True

            logger.info("Inserting test data into PostgreSQL database...")
            async with self.conn.transaction():
                await self._insert_customers_data()
                await self._insert_inventory_data()
                await self._insert_orders_data()

            logger.info("Test data inserted successfully")
            return True

        except Exception as e:
            error_msg = f"Failed to insert test data: {str(e)}"
            logger.error(error_msg)
            raise PostgreSQLSchemaError(error_msg) from e

    async def _insert_customers_data(self) -> None:
        """Insert customer test data."""

        customers_data = [
            ("cust001", "John", "Smith", "john.smith@email.com", "555-0123", "123 Main St", "New York", "NY", "10001", "2024-01-15"),
            ("cust002", "Sarah", "Johnson", "sarah.j@email.com", "555-0456", "456 Oak Ave", "Los Angeles", "CA", "90210", "2024-02-20"),
            ("cust003", "Mike", "Chen", "mike.chen@email.com", "555-0789", "789 Pine Rd", "Chicago", "IL", "60601", "2024-03-10"),
            ("cust004", "Emma", "Davis", "emma.d@email.com", "555-0321", "321 Elm St", "Miami", "FL", "33101", "2024-04-05"),
            ("cust005", "Alex", "Wilson", "alex.w@email.com", "555-0654", "654 Maple Dr", "Seattle", "WA", "98101", "2024-05-12")
        ]
        
        async with self.conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO customers (customer_id, first_name, last_name, email, phone, address, city, state, zip_code, created_date)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                customers_data,
            )

        logger.debug(f"Inserted {len(customers_data)} customers")

    async def _insert_inventory_data(self) -> None:
        """Insert inventory test data."""

        inventory_data = [
            ("HD001", "ZenSound Wireless Headphones", "headphones", 25, True, 10, 50, "2024-06-15", 149.99),
            ("HD002", "AudioMax Pro Headphones", "headphones", 18, True, 8, 40, "2024-06-20", 199.99),
            ("HD003", "BassBoost Gaming Headset", "headphones", 3, False, 5, 30, "2024-05-25", 89.99),  # 'low' -> False
            ("SW001", "VitaFit Smartwatch", "watch", 15, True, 5, 30, "2024-06-20", 299.99),
            ("SW002", "TechTime Pro Watch", "watch", 8, True, 3, 20, "2024-06-10", 399.99),
            ("SP001", "FitTrack Wireless Speaker", "speaker", 22, True, 8, 35, "2024-06-25", 79.99),
            ("SP002", "SoundWave Bluetooth Speaker", "speaker", 0, False, 5, 25, "2024-05-15", 129.99),  # 'no' -> False
            ("CH001", "QuickCharge Wireless Charger", "charger", 35, True, 15, 60, "2024-06-30", 39.99),
            ("PH001", "TechPhone Pro Max", "phone", 12, True, 5, 25, "2024-06-18", 899.99),
            ("TB001", "WorkTab Pro Tablet", "tablet", 7, True, 3, 15, "2024-06-12", 549.99)
        ]
        
        async with self.conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO inventory (product_id, product_name, category, quantity, in_stock, reorder_threshold, reorder_quantity, last_restock_date, price_per_unit)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                inventory_data,
            )

        logger.debug(f"Inserted {len(inventory_data)} inventory items")

    async def _insert_orders_data(self) -> None:
        """Insert orders test data."""

        # Fixed base date (see DEFAULT_SEED_BASE_DATE) instead of today
        base_date = datetime.fromisoformat(os.getenv("SEED_BASE_DATE", DEFAULT_SEED_BASE_DATE))

        orders_data = [
            # Customer cust001 orders
            ("ORD-2024-001", "cust001", "HD001", "ZenSound Wireless Headphones", "processing", "preparing", None, 
             (base_date + timedelta(days=1)).strftime('%Y-%m-%d'), 
             (base_date + timedelta(days=5)).strftime('%Y-%m-%d'), 1, 149.99, 149.99),
            ("ORD-2024-002", "cust001", "SW001", "VitaFit Smartwatch", "shipped", "in_transit", None,
             (base_date + timedelta(days=3)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=7)).strftime('%Y-%m-%d'), 1, 299.99, 299.99),
            ("ORD-2024-003", "cust001", "CH001", "QuickCharge Wireless Charger", "delivered", "delivered", None,
             (base_date + timedelta(days=10)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=12)).strftime('%Y-%m-%d'), 2, 39.99, 79.98),
             
            # Customer cust002 orders
            ("ORD-2024-004", "cust002", "HD002", "AudioMax Pro Headphones", "delivered", "delivered", "return_requested",
             (base_date + timedelta(days=5)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=8)).strftime('%Y-%m-%d'), 1, 199.99, 199.99),
            ("ORD-2024-005", "cust002", "SP001", "FitTrack Wireless Speaker", "shipped", "in_transit", None,
             (base_date + timedelta(days=15)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=18)).strftime('%Y-%m-%d'), 1, 79.99, 79.99),
             
            # Customer cust003 orders
            ("ORD-2024-006", "cust003", "PH001", "TechPhone Pro Max", "processing", "preparing", None,
             (base_date + timedelta(days=12)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=16)).strftime('%Y-%m-%d'), 1, 899.99, 899.99),
            ("ORD-2024-007", "cust003", "TB001", "WorkTab Pro Tablet", "delivered", "delivered", "exchange_completed",
             (base_date + timedelta(days=8)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=11)).strftime('%Y-%m-%d'), 1, 549.99, 549.99),
             
            # Customer cust004 orders
            ("ORD-2024-008", "cust004", "HD003", "BassBoost Gaming Headset", "cancelled", "cancelled", None,
             (base_date + timedelta(days=20)).strftime('%Y-%m-%d'), None, 1, 89.99, 89.99),
            ("ORD-2024-009", "cust004", "SW002", "TechTime Pro Watch", "shipped", "shipped", None,
             (base_date + timedelta(days=22)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=25)).strftime('%Y-%m-%d'), 1, 399.99, 399.99),
             
            # Customer cust005 orders
            ("ORD-2024-010", "cust005", "SP002", "SoundWave Bluetooth Speaker", "processing", "preparing", None,
             (base_date + timedelta(days=25)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=28)).strftime('%Y-%m-%d'), 1, 129.99, 129.99),
            ("ORD-2024-011", "cust005", "HD001", "ZenSound Wireless Headphones", "delivered", "delivered", None,
             (base_date + timedelta(days=18)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=21)).strftime('%Y-%m-%d'), 1, 149.99, 149.99),
            ("ORD-2024-012", "cust005", "CH001", "QuickCharge Wireless Charger", "processing", "preparing", None,
             (base_date + timedelta(days=28)).strftime('%Y-%m-%d'),
             (base_date + timedelta(days=31)).strftime('%Y-%m-%d'), 3, 39.99, 119.97)
        ]
        
        async with self.conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO orders (order_id, customer_id, product_id, product_name, order_status, shipping_status, return_exchange_status, order_date, delivery_date, quantity, price_per_unit, total_amount)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                orders_data,
            )

        logger.debug(f"Inserted {len(orders_data)} orders")

    async def verify_schema(self) -> Dict[str, Any]:
        """
        Verify that the schema was created correctly.

        Returns:
            Dictionary with verification results

        Raises:
            PostgreSQLSchemaError: If verification fails
        """
        try:
            if not self.conn:
                await self.initialize()

            tables = {
                name: {"exists": True, "row_count": await self._count(name)}
                for name in ("customers", "inventory", "orders")
            }
            index_rows = await self._execute_sql(
                """
                SELECT indexname FROM pg_indexes
                WHERE tablename IN ('orders', 'inventory', 'customers')
                ORDER BY indexname
                """
            )
            index_names = [row["indexname"] for row in index_rows]

            logger.info(
                "Database contains: "
                + ", ".join(f"{info['row_count']} {name}" for name, info in tables.items())
                + f", {len(index_names)} indexes"
            )
            return {
                "schema_valid": all(info["row_count"] > 0 for info in tables.values()),
                "tables": tables,
                "indexes": index_names,
            }

        except Exception as e:
            error_msg = f"Schema verification failed: {str(e)}"
            logger.error(error_msg)
            raise PostgreSQLSchemaError(error_msg) from e

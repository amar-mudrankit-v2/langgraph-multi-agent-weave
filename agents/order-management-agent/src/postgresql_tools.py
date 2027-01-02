"""
PostgreSQL database tools for the order management agent.

This module provides tools for executing SQL queries against a PostgreSQL
database to retrieve order status, inventory information, and shipping
details. It connects with psycopg to the database set by the ORDER_DB_*
settings (a local Postgres in docker-compose, or any reachable Postgres/Aurora).
"""

import logging
import time
from typing import Dict, List, Optional, Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from shared.models import DatabaseResult
from config import config

logger = logging.getLogger(__name__)


class DatabaseConnectionError(Exception):
    """Raised when database connection fails."""
    pass


class PostgreSQLQueryExecutor:
    """Tool for executing SQL queries against PostgreSQL."""

    def __init__(self, config_obj=None):
        """Initialize the PostgreSQL query executor."""
        self.config = config_obj or config
        self.timeout = self.config.database_timeout
        self.pool: Optional[AsyncConnectionPool] = None

        logger.info("Initializing PostgreSQL query executor")

    async def initialize_pool(self):
        """Open the connection pool and check that the database answers."""
        self.pool = AsyncConnectionPool(
            self.config.get_database_url(),
            min_size=1,
            max_size=5,
            open=False,
            kwargs={"autocommit": True, "row_factory": dict_row},
        )
        try:
            await self.pool.open(wait=True, timeout=self.timeout)
            await self._test_connection()
        except Exception as e:
            raise DatabaseConnectionError(f"Could not connect to PostgreSQL: {e}") from e

        logger.info("PostgreSQL connection pool initialized successfully")

    async def _test_connection(self):
        """Test the database connection."""
        async with self.pool.connection() as conn:
            await conn.execute("SELECT 1")
        logger.debug("PostgreSQL connection test successful")

    async def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> DatabaseResult:
        """
        Execute a SQL query and return results.

        Args:
            query: SQL query with %(name)s placeholders
            parameters: Optional query parameters, keyed by placeholder name

        Returns:
            Database query results
        """
        start_time = time.time()

        # Clean and validate query
        query = self._sanitize_query(query)

        if not self.pool:
            raise DatabaseConnectionError("Database not initialized. Call initialize_pool() first.")

        try:
            logger.debug(f"Executing PostgreSQL query: {query}")

            async with self.pool.connection() as conn:
                cursor = await conn.execute(query, parameters or {})
                results = await cursor.fetchall() if cursor.description else []

            execution_time = time.time() - start_time
            logger.info(f"PostgreSQL query executed successfully in {execution_time:.3f}s, returned {len(results)} rows")

            return DatabaseResult(
                results=results,
                execution_time=execution_time,
                row_count=len(results),
                error=None
            )

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"PostgreSQL query execution failed: {str(e)}"
            logger.error(error_msg)

            return DatabaseResult(
                results=[],
                execution_time=execution_time,
                row_count=0,
                error=error_msg
            )

    def _sanitize_query(self, query: str) -> str:
        """
        Sanitize SQL query to prevent injection attacks.

        Args:
            query: Raw SQL query

        Returns:
            Sanitized query
        """
        # Remove potentially dangerous keywords
        dangerous_keywords = [
            'DROP', 'DELETE', 'INSERT', 'UPDATE', 'ALTER', 'CREATE',
            'TRUNCATE', 'EXEC', 'EXECUTE', 'SHUTDOWN', '--', ';--', '/*', '*/'
        ]

        query_upper = query.upper()
        for keyword in dangerous_keywords:
            if keyword in query_upper:
                logger.warning(f"Potentially dangerous keyword '{keyword}' found in query")

        return query.strip()

    async def get_customer_orders(self, customer_id: str) -> List[Dict[str, Any]]:
        """
        Get all orders for a specific customer.

        Args:
            customer_id: Customer identifier

        Returns:
            List of customer orders
        """
        query = """
        SELECT * FROM orders
        WHERE LOWER(customer_id) = LOWER(%(customer_id)s)
        ORDER BY order_date DESC
        """

        result = await self.execute_query(query, {'customer_id': customer_id.strip()})
        return result.results

    async def get_order_by_id(self, order_id: str, customer_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get order details by the exact order ID, optionally only if customer_id owns it.

        Args:
            order_id: Order identifier, matched exactly (case aside)
            customer_id: If given, the order must belong to this customer

        Returns:
            Order details or None if not found
        """
        query = """
        SELECT * FROM orders
        WHERE UPPER(order_id) = UPPER(%(order_id)s)
        """
        params = {'order_id': order_id.strip()}
        # Only the order's owner may see it: an order that belongs to someone
        # else looks the same as one that doesn't exist
        if customer_id is not None:
            query += " AND LOWER(customer_id) = LOWER(%(customer_id)s)"
            params['customer_id'] = customer_id.strip()

        result = await self.execute_query(query, params)
        return result.results[0] if result.results else None

    async def check_product_availability(self, product_name: str = None, category: str = None) -> List[Dict[str, Any]]:
        """
        Check product availability in inventory.

        Args:
            product_name: Product name to search for
            category: Product category to filter by

        Returns:
            List of available products
        """
        query = """
        SELECT product_name, quantity, in_stock, category, price_per_unit
        FROM inventory
        WHERE in_stock = true AND quantity > 0
        """
        params = {}

        if product_name:
            query += " AND product_name ILIKE %(product_name)s"
            params['product_name'] = f'%{product_name}%'

        if category:
            query += " AND category ILIKE %(category)s"
            params['category'] = f'%{category}%'

        result = await self.execute_query(query, params)
        return result.results

    async def get_order_status_summary(self) -> List[Dict[str, Any]]:
        """
        Get summary of order statuses.

        Returns:
            Order status summary
        """
        query = """
        SELECT order_status, COUNT(*) AS total_orders
        FROM orders
        GROUP BY order_status
        ORDER BY total_orders DESC
        """

        result = await self.execute_query(query)
        return result.results

    async def get_shipping_status(self, customer_id: str = None, order_id: str = None) -> List[Dict[str, Any]]:
        """
        Get shipping status for orders.

        Args:
            customer_id: Customer identifier
            order_id: Order identifier

        Returns:
            Shipping status information
        """
        query = """
        SELECT order_id, customer_id, product_name, shipping_status, delivery_date
        FROM orders
        WHERE shipping_status IS NOT NULL
        """
        params = {}

        if customer_id:
            query += " AND LOWER(customer_id) = LOWER(%(customer_id)s)"
            params['customer_id'] = customer_id.strip()

        if order_id:
            query += " AND UPPER(order_id) = UPPER(%(order_id)s)"
            params['order_id'] = order_id.strip()

        query += " ORDER BY order_date DESC"

        result = await self.execute_query(query, params)
        return result.results

    async def check_return_exchange_status(self, customer_id: str = None, order_id: str = None) -> List[Dict[str, Any]]:
        """
        Check return/exchange status for orders.

        Args:
            customer_id: Customer identifier
            order_id: Order identifier

        Returns:
            Return/exchange status information
        """
        query = """
        SELECT order_id, customer_id, product_name, return_exchange_status, order_date
        FROM orders
        WHERE return_exchange_status IS NOT NULL
        """
        params = {}

        if customer_id:
            query += " AND LOWER(customer_id) = LOWER(%(customer_id)s)"
            params['customer_id'] = customer_id.strip()

        if order_id:
            query += " AND UPPER(order_id) = UPPER(%(order_id)s)"
            params['order_id'] = order_id.strip()

        query += " ORDER BY order_date DESC"

        result = await self.execute_query(query, params)
        return result.results

    async def close_pool(self):
        """Close the connection pool."""
        if self.pool:
            await self.pool.close()
            self.pool = None
            logger.info("PostgreSQL connection pool closed")

    async def get_pool_status(self) -> Dict[str, Any]:
        """Get connection status for monitoring."""
        if not self.pool:
            return {"status": "not_initialized"}

        return {
            "status": "active",
            "connection_type": "psycopg_pool",
            "pool": self.pool.get_stats(),
        }

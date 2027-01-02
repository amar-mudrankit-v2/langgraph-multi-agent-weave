"""Unit tests: the SQL and parameters each order query sends, with a fake pool."""

from contextlib import asynccontextmanager

import pytest

from postgresql_tools import DatabaseConnectionError, PostgreSQLQueryExecutor


class FakeCursor:
    def __init__(self, rows, description=True):
        self._rows = rows
        self.description = description

    async def fetchall(self):
        return self._rows


class FakeConnection:
    def __init__(self, pool):
        self.pool = pool

    async def execute(self, query, params):
        if self.pool.error:
            raise self.pool.error
        self.pool.calls.append((" ".join(query.split()), params))
        return FakeCursor(self.pool.rows)


class FakePool:
    """Records every query instead of running it."""

    def __init__(self, rows=None, error=None):
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls = []

    @asynccontextmanager
    async def connection(self):
        yield FakeConnection(self)


def executor_with(pool):
    executor = PostgreSQLQueryExecutor()
    executor.pool = pool
    return executor


async def test_order_by_id_matches_exactly_ignoring_case():
    pool = FakePool(rows=[{"order_id": "ORD-2024-001"}])
    order = await executor_with(pool).get_order_by_id(" ord-2024-001 ")

    assert order == {"order_id": "ORD-2024-001"}
    query, params = pool.calls[0]
    # No substring match: "ORD-2024-01" must not find ORD-2024-010
    assert "WHERE UPPER(order_id) = UPPER(%(order_id)s)" in query
    assert "customer_id" not in query
    assert params == {"order_id": "ord-2024-001"}


async def test_order_by_id_can_require_the_owner():
    pool = FakePool()
    await executor_with(pool).get_order_by_id("ORD-2024-004", customer_id="cust001")

    query, params = pool.calls[0]
    assert "AND LOWER(customer_id) = LOWER(%(customer_id)s)" in query
    assert params == {"order_id": "ORD-2024-004", "customer_id": "cust001"}


async def test_order_by_id_returns_none_when_missing():
    assert await executor_with(FakePool(rows=[])).get_order_by_id("nope") is None


async def test_customer_orders_newest_first():
    pool = FakePool()
    await executor_with(pool).get_customer_orders("cust001")

    query, params = pool.calls[0]
    assert "WHERE LOWER(customer_id) = LOWER(%(customer_id)s)" in query
    assert query.endswith("ORDER BY order_date DESC")
    assert params == {"customer_id": "cust001"}


@pytest.mark.parametrize(
    "kwargs, expected_filters, expected_params",
    [
        ({}, [], {}),
        ({"product_name": "zen"}, ["product_name ILIKE %(product_name)s"], {"product_name": "%zen%"}),
        ({"category": "head"}, ["category ILIKE %(category)s"], {"category": "%head%"}),
        (
            {"product_name": "zen", "category": "head"},
            ["product_name ILIKE %(product_name)s", "category ILIKE %(category)s"],
            {"product_name": "%zen%", "category": "%head%"},
        ),
    ],
)
async def test_product_availability_filters(kwargs, expected_filters, expected_params):
    pool = FakePool()
    await executor_with(pool).check_product_availability(**kwargs)

    query, params = pool.calls[0]
    assert "WHERE in_stock = true AND quantity > 0" in query
    for condition in expected_filters:
        assert f"AND {condition}" in query
    assert params == expected_params


@pytest.mark.parametrize("method", ["get_shipping_status", "check_return_exchange_status"])
async def test_status_queries_filter_by_customer_and_order(method):
    pool = FakePool()
    await getattr(executor_with(pool), method)(customer_id="cust002", order_id="ORD-2024-004")

    query, params = pool.calls[0]
    assert ("AND LOWER(customer_id) = LOWER(%(customer_id)s) AND UPPER(order_id) = UPPER(%(order_id)s)"
            in query)
    assert query.endswith("ORDER BY order_date DESC")
    assert params == {"customer_id": "cust002", "order_id": "ORD-2024-004"}


async def test_status_summary_has_no_parameters():
    pool = FakePool()
    await executor_with(pool).get_order_status_summary()

    query, params = pool.calls[0]
    assert "GROUP BY order_status" in query
    assert params == {}


async def test_query_error_is_returned_not_raised():
    result = await executor_with(FakePool(error=RuntimeError("boom"))).execute_query("SELECT 1")

    assert result.results == []
    assert result.row_count == 0
    assert "boom" in result.error


async def test_query_before_initialize_raises():
    with pytest.raises(DatabaseConnectionError):
        await PostgreSQLQueryExecutor().execute_query("SELECT 1")

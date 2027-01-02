"""
Integration tests against a real PostgreSQL.

Run with a PostgreSQL reachable through the ORDER_DB_* settings, for example
`docker compose up -d postgres`. Each test gets its own temporary database
(see conftest.py); without a reachable server the tests are skipped.
"""

import asyncio
import operator
from typing import Annotated, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.graph import END, START, StateGraph

from config import config
from db_init import DatabaseInitializer
from agent_common.memory import PostgresCheckpointer
from postgresql_tools import PostgreSQLQueryExecutor

pytestmark = pytest.mark.integration


@pytest.fixture
async def seeded_executor(pg_database):
    await DatabaseInitializer(config).initialize_database()
    executor = PostgreSQLQueryExecutor(config)
    await executor.initialize_pool()
    yield executor
    await executor.close_pool()


# --- Order data ---------------------------------------------------------------

async def test_initialize_creates_and_seeds_once(pg_database):
    first = await DatabaseInitializer(config).initialize_database()
    second = await DatabaseInitializer(config).initialize_database()

    counts = {name: info["row_count"] for name, info in first["verification_details"]["tables"].items()}
    assert counts == {"customers": 5, "inventory": 10, "orders": 12}
    assert first["verification_passed"]
    # Running again (every agent restart) does not duplicate rows
    assert second["verification_details"]["tables"] == first["verification_details"]["tables"]


async def test_order_lookup(seeded_executor):
    order = await seeded_executor.get_order_by_id("ord-2024-001")
    assert order["order_id"] == "ORD-2024-001"
    assert order["order_status"] == "processing"
    assert str(order["order_date"]) == "2024-06-02"


async def test_customer_orders(seeded_executor):
    orders = await seeded_executor.get_customer_orders("cust001")
    assert [o["order_id"] for o in orders] == ["ORD-2024-003", "ORD-2024-002", "ORD-2024-001"]


async def test_product_availability(seeded_executor):
    in_stock = await seeded_executor.check_product_availability(category="headphones")
    # BassBoost (3 left, flagged out of stock) is excluded
    assert {p["product_name"] for p in in_stock} == {"ZenSound Wireless Headphones", "AudioMax Pro Headphones"}


async def test_shipping_and_returns(seeded_executor):
    shipping = await seeded_executor.get_shipping_status(customer_id="cust002")
    assert [(o["order_id"], o["shipping_status"]) for o in shipping] == [
        ("ORD-2024-005", "in_transit"),
        ("ORD-2024-004", "delivered"),
    ]
    returns = await seeded_executor.check_return_exchange_status()
    assert {o["order_id"]: o["return_exchange_status"] for o in returns} == {
        "ORD-2024-004": "return_requested",
        "ORD-2024-007": "exchange_completed",
    }


async def test_bad_query_returns_error(seeded_executor):
    result = await seeded_executor.execute_query("SELECT * FROM no_such_table")
    assert result.row_count == 0
    assert "no_such_table" in result.error


async def test_partial_customer_id_does_not_return_other_customers(seeded_executor):
    assert await seeded_executor.get_customer_orders("cust00") == []


async def test_partial_order_id_finds_nothing(seeded_executor):
    # The sample matched substrings: ORD-2024-01 returned cust005's ORD-2024-010
    assert await seeded_executor.get_order_by_id("ORD-2024-01") is None
    assert await seeded_executor.get_shipping_status(order_id="ORD-2024-01") == []


async def test_another_customers_order_is_not_found(seeded_executor):
    assert await seeded_executor.get_order_by_id("ORD-2024-004", customer_id="cust001") is None
    own = await seeded_executor.get_order_by_id("ORD-2024-004", customer_id="CUST002")
    assert own["product_name"] == "AudioMax Pro Headphones"


# --- Conversation memory ------------------------------------------------------

class State(TypedDict):
    messages: Annotated[list, operator.add]


def counting_graph():
    graph = StateGraph(State)
    graph.add_node("count", lambda s: {"messages": [f"seen {len(s['messages'])}"]})
    graph.add_edge(START, "count")
    graph.add_edge("count", END)
    return graph


async def test_memory_survives_restart(pg_database):
    session = {"configurable": {"thread_id": "session-1"}}

    first = PostgresCheckpointer(schema="supervisor_memory")
    await counting_graph().compile(checkpointer=first).ainvoke({"messages": ["hi"]}, session)
    await first.aclose()

    restarted = PostgresCheckpointer(schema="supervisor_memory")
    result = await counting_graph().compile(checkpointer=restarted).ainvoke({"messages": ["again"]}, session)
    await restarted.aclose()

    assert result["messages"] == ["hi", "seen 1", "again", "seen 3"]


async def test_agents_sharing_a_session_id_keep_separate_memory(pg_database):
    # Regression test: the supervisor and sub-agents use the same session id,
    # and in shared tables one agent loaded the other's saved state.
    session = {"configurable": {"thread_id": "session-1"}}
    supervisor = PostgresCheckpointer(schema="supervisor_memory")
    order_agent = PostgresCheckpointer(schema="order_management_memory")

    await counting_graph().compile(checkpointer=supervisor).ainvoke({"messages": ["a", "b", "c"]}, session)
    result = await counting_graph().compile(checkpointer=order_agent).ainvoke({"messages": ["x"]}, session)
    await supervisor.aclose()
    await order_agent.aclose()

    assert result["messages"] == ["x", "seen 1"]


async def test_concurrent_first_start_does_not_deadlock(pg_database):
    # Regression test: several agents creating their tables at once deadlocked.
    checkpointers = [PostgresCheckpointer(schema=f"agent{i}_memory") for i in range(4)]
    session = {"configurable": {"thread_id": "session-1"}}
    try:
        await asyncio.wait_for(
            asyncio.gather(*(cp.aget_tuple(session) for cp in checkpointers)),
            timeout=60,
        )
    finally:
        for cp in checkpointers:
            await cp.aclose()


# --- The order agent itself (no model needed) ---------------------------------

async def test_order_tools_read_the_database(pg_database, dummy_llm_key):
    from agent import SimpleGraphOrderAgent

    agent = SimpleGraphOrderAgent()
    await agent.startup()
    try:
        tools = {t.name: t for t in agent.tools}
        as_cust001 = {"configurable": {"customer_id": "cust001"}}
        answer = await tools["query_order_by_id"].ainvoke({"order_id": "ORD-2024-002"}, config=as_cust001)
        assert answer == (
            "Order ORD-2024-002: 1 x VitaFit Smartwatch at 299.99 each, total 299.99. Ordered 2024-06-04, "
            "expected delivery 2024-06-08. Order status: shipped; shipping: in_transit."
        )
        orders = await tools["query_customer_orders"].ainvoke({"customer_id": "cust001"}, config=as_cust001)
        assert "has 3 orders" in orders and "2 x QuickCharge Wireless Charger" in orders
    finally:
        await agent.shutdown()
        if agent.checkpointer:
            await agent.checkpointer.aclose()


async def test_order_tools_only_show_the_signed_in_customers_orders(pg_database, dummy_llm_key):
    from agent import SIGN_IN_REQUIRED, SimpleGraphOrderAgent

    agent = SimpleGraphOrderAgent()
    await agent.startup()
    try:
        tools = {t.name: t for t in agent.tools}
        as_cust001 = {"configurable": {"customer_id": "cust001"}}
        # Another customer's order looks like a missing one
        other = await tools["query_order_by_id"].ainvoke({"order_id": "ORD-2024-004"}, config=as_cust001)
        assert other.startswith("No order ORD-2024-004 was found") and "AudioMax" not in other
        partial = await tools["query_order_by_id"].ainvoke({"order_id": "ORD-2024-01"}, config=as_cust001)
        assert "SoundWave" not in partial and "ORD-2024-010" not in partial
        # Asking for another customer by ID is refused, whatever the model passes
        for name in ["query_customer_orders", "check_shipping_status", "check_return_status"]:
            refused = await tools[name].ainvoke({"customer_id": "cust002"}, config=as_cust001)
            assert "Only the signed-in customer's own orders" in refused, name
        # Status lookups with no customer ID still use the signed-in one
        shipping = await tools["check_shipping_status"].ainvoke({}, config=as_cust001)
        assert "ORD-2024-002" in shipping and "ORD-2024-005" not in shipping
        # Nobody signed in: nothing is shown
        assert await tools["query_order_by_id"].ainvoke({"order_id": "ORD-2024-001"}) == SIGN_IN_REQUIRED
    finally:
        await agent.shutdown()
        if agent.checkpointer:
            await agent.checkpointer.aclose()


async def test_order_service_starts_and_reports_healthy(pg_database, dummy_llm_key):
    import main

    def run_service():
        # TestClient runs the app's startup and shutdown in its own event loop
        with TestClient(main.app) as client:
            return client.get("/health")

    response = await asyncio.to_thread(run_service)
    assert response.status_code == 200

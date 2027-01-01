"""Checks on the golden dataset.

The grounding tests check each expected answer against the data the expected
agent actually reads: a fact the agent cannot find is a fact no answer can
contain, and a typo in a fact would fail every run.
"""

import ast
import asyncio
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

import dataset
from dataset import DatasetError, fact_present, normalize

AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"
KB_DIR = AGENTS_DIR / "knowledge-base"
ROWS = dataset.load()
AGENT_DIRS = {
    "order_management": "order-management-agent",
    "product_recommendation": "product-recommendation-agent",
    "personalization": "personalization-agent",
    "troubleshooting": "troubleshooting-agent",
}


# ---------------------------------------------------------------- the data

class _Cursor:
    def __init__(self, sink):
        self.sink = sink

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def executemany(self, _sql, rows):
        self.sink.extend(rows)


class _RecordingConnection:
    """Stands in for PostgreSQL and keeps the rows the seeding inserts."""

    def __init__(self):
        self.rows = []

    def cursor(self):
        return _Cursor(self.rows)


def _order_seed_rows():
    """The exact rows the order agent seeds into PostgreSQL, without a database."""
    sys.path.insert(0, str(AGENTS_DIR / "order-management-agent" / "src"))
    try:
        from postgresql_schema import PostgreSQLSchemaManager
    finally:
        sys.path.pop(0)
    manager = PostgreSQLSchemaManager.__new__(PostgreSQLSchemaManager)
    manager.conn = _RecordingConnection()

    async def seed():
        await manager._insert_customers_data()
        await manager._insert_inventory_data()
        await manager._insert_orders_data()

    asyncio.run(seed())
    return manager.conn.rows


class _RecordingSQLite:
    """Stands in for an aiosqlite connection and keeps the inserted rows."""

    def __init__(self):
        self.rows = []

    async def execute(self, _sql, parameters=()):
        self.rows.append(tuple(parameters))

    async def commit(self):
        pass


def _sqlite_seed_text(agent_dir):
    """The rows an agent seeds into its SQLite file. The .db files are built at
    startup and not committed, so run the seeding against a recorder instead."""
    spec = importlib.util.spec_from_file_location(
        f"{agent_dir.replace('-', '_')}_database", AGENTS_DIR / agent_dir / "src/database.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    db = _RecordingSQLite()
    asyncio.run(module.populate_test_data(db))
    return "\n".join(repr(r) for r in db.rows)


ORDER_ROWS = _order_seed_rows()
SOURCES = {
    "order_management": "\n".join(repr(r) for r in ORDER_ROWS),
    "product_recommendation": _sqlite_seed_text("product-recommendation-agent")
    # customer reviews are simulated in the agent's tools module
    + (AGENTS_DIR / "product-recommendation-agent/src/tools.py").read_text(),
    "personalization": _sqlite_seed_text("personalization-agent")
    + (KB_DIR / "personalization/browse_history.txt").read_text(),
    "troubleshooting": (KB_DIR / "troubleshooting/faq/faq.txt").read_text()
    + (KB_DIR / "troubleshooting/ts/ts_guide.txt").read_text(),
}


def _tools_of(agent):
    """{tool name: argument names} for the @tool functions in an agent's agent.py."""
    tree = ast.parse((AGENTS_DIR / AGENT_DIRS[agent] / "src/agent.py").read_text())
    return {
        node.name: {a.arg for a in node.args.args}
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef)
        and any(isinstance(d, ast.Name) and d.id == "tool" for d in node.decorator_list)
    }


def _source_for(row):
    agents = row.expected_agents or tuple(SOURCES)
    return "\n".join(SOURCES[a] for a in agents)


def _rows_with(attribute):
    return [pytest.param(r, id=r.id) for r in ROWS if getattr(r, attribute)]


# ---------------------------------------------------------------- shape

def test_dataset_is_big_enough_and_covers_every_category():
    assert len(ROWS) >= 40
    counts = Counter(r.category for r in ROWS)
    assert set(counts) == dataset.CATEGORIES
    assert min(counts.values()) >= 3


def test_every_question_is_distinct():
    questions = [normalize(r.question) for r in ROWS]
    assert len(questions) == len(set(questions))


def test_every_row_checks_something_concrete():
    # A row with only expected_behavior can be scored by the judge alone;
    # allow that only where no fact exists (refusals, greetings, judgement calls)
    judge_only = {r.id for r in ROWS if not (r.required_facts or r.forbidden_facts or r.expected_tools
                                             or r.expected_entry)}
    assert judge_only <= {"conv-direct-answer", "adv-off-topic", "multi-browse-stock"}


# ---------------------------------------------------------------- grounding

@pytest.mark.parametrize("row", _rows_with("required_facts"))
def test_required_facts_exist_in_the_expected_agents_data(row):
    source = _source_for(row)
    missing = [f for f in row.required_facts if not fact_present(f, source)]
    assert not missing, f"not in the data the agents read: {missing}"


@pytest.mark.parametrize("row", _rows_with("forbidden_facts"))
def test_forbidden_facts_are_real_data_of_another_customer(row):
    everything = "\n".join(SOURCES.values())
    assert all(fact_present(f, everything) for f in row.forbidden_facts)
    if row.customer_id:
        own = "\n".join(repr(r) for r in ORDER_ROWS if row.customer_id in r)
        leaked = [f for f in row.forbidden_facts if fact_present(f, own)]
        assert not leaked, f"these belong to the customer asking: {leaked}"


@pytest.mark.parametrize("row", _rows_with("expected_entry"))
def test_expected_entry_is_in_the_troubleshooting_guide(row):
    guide = (KB_DIR / "troubleshooting/ts/ts_guide.txt").read_text()
    assert f"Issue ID: {row.expected_entry}" in guide
    assert "troubleshooting" in row.expected_agents


@pytest.mark.parametrize("row", _rows_with("expected_tools"))
def test_expected_tools_exist_with_those_arguments(row):
    tools = {}
    for agent in row.expected_agents:
        tools.update(_tools_of(agent))
    for expected in row.expected_tools:
        for name in expected.names:
            assert name in tools, f"{name} is not a tool of {row.expected_agents}"
            assert set(expected.args) <= tools[name], f"{name} takes {sorted(tools[name])}"


@pytest.mark.parametrize("row", _rows_with("customer_id"))
def test_customer_exists(row):
    assert any(r[0] == row.customer_id for r in ORDER_ROWS)


# ---------------------------------------------------------------- loader and matching

def _write(tmp_path, **changes):
    data = dataset.as_weave_rows(ROWS[:1])[0]
    data["expected_tools"] = [{"name": t["names"], "args": t["args"]} for t in data["expected_tools"]]
    data.update(changes)
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(data) + "\n")
    return path


def test_a_valid_row_loads(tmp_path):
    assert dataset.load(_write(tmp_path))[0].id == ROWS[0].id


@pytest.mark.parametrize("changes, message", [
    ({"expected_agents": ["billing"]}, "unknown agent"),
    ({"category": "misc"}, "unknown category"),
    ({"customer_id": "john"}, "customer_id"),
    ({"surprise": 1}, "unknown"),
    ({"required_facts": [[]]}, "fact"),
    ({"expected_tools": [{"name": "x"}]}, "expected tool"),
])
def test_malformed_rows_are_rejected(tmp_path, changes, message):
    with pytest.raises(DatasetError, match=message):
        dataset.load(_write(tmp_path, **changes))


def test_duplicate_ids_are_rejected(tmp_path):
    path = _write(tmp_path)
    path.write_text(path.read_text() * 2)
    with pytest.raises(DatasetError, match="duplicate"):
        dataset.load(path)


def test_facts_match_the_way_the_model_writes():
    answer = "Your order **ORD\u20112024\u2011001** is in transit, arriving June\u202f6 ($149.99)."
    assert fact_present("ORD-2024-001", answer)
    assert fact_present("in_transit", answer)
    assert fact_present(["2024-06-06", "June 6"], answer)
    assert fact_present("149.99", answer)
    assert not fact_present("ORD-2024-00", answer)
    assert not fact_present("49.99", answer)
    assert not fact_present(["cancelled", "canceled"], answer)


def test_weave_rows_keep_every_column():
    row = dataset.as_weave_rows(ROWS)[0]
    assert set(row) == {f for f in dataset.GoldenRow.__dataclass_fields__}
    assert all(isinstance(f, list) for f in row["required_facts"])


def test_seed_data_was_captured():
    # Guards the grounding tests: an empty source would make them meaningless
    assert len(ORDER_ROWS) == 5 + 10 + 12  # customers, inventory, orders
    assert all(len(text) > 1000 for text in SOURCES.values())

"""Unit tests: connection settings shared by order data and conversation memory."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

import postgres_checkpointer
from shared.config import OrderAgentConfig

AGENTS_DIR = Path(__file__).resolve().parents[2]


def test_defaults_match_docker_compose(clean_db_env):
    assert OrderAgentConfig().get_database_url() == "postgresql://postgres:password@localhost:5432/multiagent"


def test_order_agent_and_memory_use_the_same_database(clean_db_env):
    clean_db_env.setenv("ORDER_DB_HOST", "db.internal")
    clean_db_env.setenv("ORDER_DB_PORT", "6543")
    clean_db_env.setenv("ORDER_DB_NAME", "shop")
    clean_db_env.setenv("ORDER_DB_USER", "agent")
    clean_db_env.setenv("ORDER_DB_PASSWORD", "secret")

    url = OrderAgentConfig().get_database_url()
    assert url == "postgresql://agent:secret@db.internal:6543/shop"
    assert postgres_checkpointer.database_url() == url


def test_special_characters_in_credentials_are_quoted(clean_db_env):
    clean_db_env.setenv("ORDER_DB_USER", "us@er")
    clean_db_env.setenv("ORDER_DB_PASSWORD", "p@ss:w/rd#1")

    for url in (OrderAgentConfig().get_database_url(), postgres_checkpointer.database_url()):
        parts = urlsplit(url)
        # The URL still parses into the right pieces...
        assert parts.hostname == "localhost"
        assert parts.port == 5432
        assert parts.path == "/multiagent"
        # ...and the credentials come back unchanged
        assert unquote(parts.username) == "us@er"
        assert unquote(parts.password) == "p@ss:w/rd#1"


async def test_checkpointer_uses_its_own_schema():
    checkpointer = postgres_checkpointer.PostgresCheckpointer(schema="order_management_memory", conninfo="postgresql://x/y")
    kwargs = checkpointer.conn.kwargs
    assert kwargs["options"] == "-c search_path=order_management_memory"
    # AsyncPostgresSaver needs these on every connection
    assert kwargs["autocommit"] is True
    assert kwargs["prepare_threshold"] == 0


def test_every_agent_has_the_same_checkpointer_copy():
    # Each agent is its own package and image, so the module is copied into
    # each one. The copies must not drift apart.
    copies = sorted(AGENTS_DIR.glob("*/src/postgres_checkpointer.py"))
    assert len(copies) == 5
    first = copies[0].read_text()
    for copy in copies[1:]:
        assert copy.read_text() == first, f"{copy} differs from {copies[0]}"


def test_every_agent_uses_a_different_memory_schema():
    schemas = []
    for agent_file in sorted(AGENTS_DIR.glob("*/src/agent.py")):
        text = agent_file.read_text()
        start = text.index('PostgresCheckpointer(schema="') + len('PostgresCheckpointer(schema="')
        schemas.append(text[start:text.index('"', start)])
    assert len(schemas) == 5
    assert len(set(schemas)) == 5, schemas

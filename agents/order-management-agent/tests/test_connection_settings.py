"""Unit tests: connection settings shared by order data and conversation memory."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

from agent_common import memory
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
    assert memory.database_url() == url


def test_special_characters_in_credentials_are_quoted(clean_db_env):
    clean_db_env.setenv("ORDER_DB_USER", "us@er")
    clean_db_env.setenv("ORDER_DB_PASSWORD", "p@ss:w/rd#1")

    for url in (OrderAgentConfig().get_database_url(), memory.database_url()):
        parts = urlsplit(url)
        # The URL still parses into the right pieces...
        assert parts.hostname == "localhost"
        assert parts.port == 5432
        assert parts.path == "/multiagent"
        # ...and the credentials come back unchanged
        assert unquote(parts.username) == "us@er"
        assert unquote(parts.password) == "p@ss:w/rd#1"


def test_every_agent_uses_a_different_memory_schema():
    schemas = []
    for agent_file in sorted(AGENTS_DIR.glob("*/src/agent.py")):
        text = agent_file.read_text()
        start = text.index('PostgresCheckpointer(schema="') + len('PostgresCheckpointer(schema="')
        schemas.append(text[start:text.index('"', start)])
    assert len(schemas) == 5
    assert len(set(schemas)) == 5, schemas

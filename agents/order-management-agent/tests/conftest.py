"""
Shared fixtures.

Unit tests need nothing running. Integration tests (marked `integration`)
need a PostgreSQL reachable with the ORDER_DB_* settings (the defaults match
docker-compose.yml). Each test gets its own temporary database, so tests
never touch the `multiagent` database and leave nothing behind. Without a
reachable PostgreSQL they are skipped.
"""

import os
import uuid

import psycopg
import pytest
from psycopg import sql

import config as config_module


def _admin_url() -> str:
    """URL for the server's `postgres` database, used to create test databases."""
    cfg = config_module.config
    return cfg.get_database_url().rsplit("/", 1)[0] + "/postgres"


@pytest.fixture
async def pg_database(monkeypatch):
    """A fresh, empty database; every ORDER_DB_* user points at it."""
    try:
        admin = await psycopg.AsyncConnection.connect(_admin_url(), autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as e:
        pytest.skip(f"PostgreSQL not reachable: {e}")

    name = f"test_{uuid.uuid4().hex[:12]}"
    await admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))

    # The checkpointer reads the environment; the order agent reads its
    # config object, which was built when the module was first imported.
    monkeypatch.setenv("ORDER_DB_NAME", name)
    monkeypatch.setattr(config_module.config, "db_name", name)
    try:
        yield name
    finally:
        await admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        await admin.close()


@pytest.fixture
def clean_db_env(monkeypatch):
    """No ORDER_DB_* or SEED_BASE_DATE overrides, so defaults apply."""
    for var in ("ORDER_DB_HOST", "ORDER_DB_PORT", "ORDER_DB_NAME", "ORDER_DB_USER", "ORDER_DB_PASSWORD", "SEED_BASE_DATE"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


@pytest.fixture
def dummy_llm_key(monkeypatch):
    """
    Settings for building an agent without calling a model: the default
    provider (W&B Inference) with a fake key. Building the client makes no
    request, so nothing leaves the machine.
    """
    monkeypatch.setenv("LLM_PROVIDER", "wandb")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    # The startup connection check fails fast instead of retrying
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")

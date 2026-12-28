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
def dummy_aws_profile(tmp_path, monkeypatch):
    """
    A fake `default` AWS profile. The order agent still builds a Bedrock model
    client at startup, which needs a profile to exist; these tests never call
    the model. Remove once the model no longer runs on Bedrock.
    """
    credentials = tmp_path / "aws-credentials"
    credentials.write_text("[default]\naws_access_key_id = testing\naws_secret_access_key = testing\n")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws-config"))

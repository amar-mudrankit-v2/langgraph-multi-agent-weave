"""Unit tests: the checkpointer's first-use setup, with a fake connection pool."""

import asyncio
from contextlib import asynccontextmanager

import pytest

from agent_common import memory
from agent_common.memory import PostgresCheckpointer


class FakeLockConnection:
    def __init__(self, pool):
        self.pool = pool

    async def execute(self, query, params=None):
        query = str(query)
        self.pool.statements.append(query)
        locked = None
        if "pg_try_advisory_lock" in query:
            # Another process holds the lock for the first few tries
            locked = self.pool.lock_busy_tries <= 0
            self.pool.lock_busy_tries -= 1

        class Cursor:
            async def fetchone(self):
                return {"locked": locked}

        return Cursor()


class FakePool:
    def __init__(self, lock_busy_tries=0):
        self.lock_busy_tries = lock_busy_tries
        self.opened = 0
        self.statements = []

    async def open(self, wait=False):
        self.opened += 1

    @asynccontextmanager
    async def connection(self):
        yield FakeLockConnection(self)


def make_checkpointer(pool, setup):
    checkpointer = PostgresCheckpointer(schema="test_memory", conninfo="postgresql://x/y")
    checkpointer.conn = pool
    checkpointer.setup = setup
    return checkpointer


@pytest.fixture(autouse=True)
def fast_sleep(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(memory.asyncio, "sleep", lambda _s: real_sleep(0))


async def test_concurrent_first_use_runs_setup_once():
    calls = []

    async def setup():
        calls.append(1)
        await asyncio.sleep(0)

    pool = FakePool()
    checkpointer = make_checkpointer(pool, setup)
    await asyncio.gather(*(checkpointer._ensure_ready() for _ in range(10)))

    assert calls == [1]
    assert pool.opened == 1
    assert checkpointer._ready


async def test_creates_schema_under_the_lock_and_releases_it():
    async def setup():
        pass

    pool = FakePool()
    await make_checkpointer(pool, setup)._ensure_ready()

    assert "pg_try_advisory_lock" in pool.statements[0]
    assert any("CREATE SCHEMA IF NOT EXISTS" in s and "test_memory" in s for s in pool.statements)
    assert "pg_advisory_unlock" in pool.statements[-1]


async def test_waits_for_another_process_without_blocking_in_the_database():
    # Regression test: a blocking pg_advisory_lock call deadlocked with
    # setup()'s CREATE INDEX CONCURRENTLY in another agent. Setup must poll.
    async def setup():
        pass

    pool = FakePool(lock_busy_tries=3)
    await make_checkpointer(pool, setup)._ensure_ready()

    tries = [s for s in pool.statements if "pg_try_advisory_lock" in s]
    assert len(tries) == 4
    assert not any("pg_advisory_lock(" in s for s in pool.statements)


async def test_setup_queries_do_not_wait_on_setup_itself():
    # setup() reads and writes through _cursor, which calls _ensure_ready.
    # Inside the setup task that must return at once instead of deadlocking.
    async def setup():
        await asyncio.wait_for(checkpointer._ensure_ready(), timeout=1)

    checkpointer = make_checkpointer(FakePool(), setup)
    await asyncio.wait_for(checkpointer._ensure_ready(), timeout=2)
    assert checkpointer._ready


async def test_failed_setup_is_retried_on_next_use():
    attempts = []

    async def setup():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("database not ready")

    pool = FakePool()
    checkpointer = make_checkpointer(pool, setup)
    with pytest.raises(RuntimeError):
        await checkpointer._ensure_ready()
    assert not checkpointer._ready
    # The lock is released even though setup failed
    assert "pg_advisory_unlock" in pool.statements[-1]

    await checkpointer._ensure_ready()
    assert checkpointer._ready
    assert len(attempts) == 2


async def test_checkpointer_uses_its_own_schema():
    checkpointer = PostgresCheckpointer(schema="order_management_memory", conninfo="postgresql://x/y")
    kwargs = checkpointer.conn.kwargs
    assert kwargs["options"] == "-c search_path=order_management_memory"
    # AsyncPostgresSaver needs these on every connection
    assert kwargs["autocommit"] is True
    assert kwargs["prepare_threshold"] == 0

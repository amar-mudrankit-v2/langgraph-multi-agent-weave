"""
LangGraph checkpointer backed by PostgreSQL.

Stores conversation state in the system's one Postgres database, located by
the ORDER_DB_* settings the order agent also uses, with LangGraph's own
AsyncPostgresSaver. Two details matter here:

- Each agent keeps its checkpoints in its own Postgres schema. The supervisor
  and the sub-agents use the same session id as the thread id, and LangGraph
  ignores a checkpoint_ns set on a top-level graph, so in shared tables one
  agent would load another agent's saved state.
- The agents build their checkpointer in a synchronous constructor, so this
  subclass opens its connection pool and creates its tables on first use.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import quote

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool


def database_url() -> str:
    """Connection string from the ORDER_DB_* settings (defaults match docker-compose)."""
    user = quote(os.getenv("ORDER_DB_USER", "postgres"), safe="")
    password = quote(os.getenv("ORDER_DB_PASSWORD", "password"), safe="")
    host = os.getenv("ORDER_DB_HOST", "localhost")
    port = os.getenv("ORDER_DB_PORT", "5432")
    name = os.getenv("ORDER_DB_NAME", "multiagent")
    return f"postgresql://{user}:{password}@{host}:{port}/{name}"


# Serializes table creation across processes (an arbitrary fixed key)
_SETUP_LOCK_KEY = 74_012_026


class PostgresCheckpointer(AsyncPostgresSaver):
    """AsyncPostgresSaver in its own schema that sets itself up on first use."""

    def __init__(self, schema: str, conninfo: Optional[str] = None, max_size: int = 5):
        pool = AsyncConnectionPool(
            conninfo or database_url(),
            max_size=max_size,
            open=False,
            kwargs={
                # Settings AsyncPostgresSaver requires of its connections
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                # Unqualified table names resolve to this agent's schema
                "options": f"-c search_path={schema}",
            },
        )
        super().__init__(pool)
        self.schema = schema
        self._ready = False
        self._ready_lock = asyncio.Lock()
        self._setup_task: Optional[asyncio.Task] = None

    @staticmethod
    async def _try_lock(conn) -> bool:
        cursor = await conn.execute("SELECT pg_try_advisory_lock(%s) AS locked", (_SETUP_LOCK_KEY,))
        return (await cursor.fetchone())["locked"]

    async def _ensure_ready(self) -> None:
        if self._ready or asyncio.current_task() is self._setup_task:
            # Ready, or this is setup()'s own query running in the setup task
            return
        async with self._ready_lock:
            if self._ready:
                return
            self._setup_task = asyncio.current_task()
            try:
                await self.conn.open(wait=True)
                async with self.conn.connection() as lock_conn:
                    # Poll instead of blocking in pg_advisory_lock: setup() runs
                    # CREATE INDEX CONCURRENTLY, which waits for every running
                    # statement, so a blocked lock call would deadlock with it.
                    while not await self._try_lock(lock_conn):
                        await asyncio.sleep(0.2)
                    try:
                        await lock_conn.execute(
                            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema))
                        )
                        await self.setup()
                    finally:
                        await lock_conn.execute("SELECT pg_advisory_unlock(%s)", (_SETUP_LOCK_KEY,))
                self._ready = True
            finally:
                self._setup_task = None

    @asynccontextmanager
    async def _cursor(self, *, pipeline: bool = False):
        # Every read and write goes through _cursor, so this is the one place
        # that needs the first-use check.
        await self._ensure_ready()
        async with super()._cursor(pipeline=pipeline) as cur:
            yield cur

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self.conn.close()

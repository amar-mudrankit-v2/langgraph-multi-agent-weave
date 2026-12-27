"""
Local storage switch and SQLite checkpointer.

STORAGE_BACKEND=sqlite (the default) keeps conversation state in a local
SQLite file instead of DynamoDB. STORAGE_BACKEND=aws restores the original
AWS services. DATA_DIR sets where the .db files live (default: this folder).
Each agent keeps its own file, so the five services never share one database.
"""

import os
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


def use_sqlite_storage() -> bool:
    """True unless STORAGE_BACKEND asks for the AWS services."""
    return os.getenv("STORAGE_BACKEND", "sqlite").strip().lower() == "sqlite"


def data_dir() -> Path:
    """Folder for local .db files, created if missing."""
    path = Path(os.getenv("DATA_DIR") or Path(__file__).parent)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_sqlite_checkpointer(filename: str) -> AsyncSqliteSaver:
    """
    Build an async SQLite checkpointer. Must be called inside a running event
    loop; the connection opens on first use and tables are created then.
    """
    return AsyncSqliteSaver(aiosqlite.connect(data_dir() / filename))

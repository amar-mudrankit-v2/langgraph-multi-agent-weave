"""
Browsing history for the Personalization Agent, from
agents/knowledge-base/personalization/browse_history.txt, read locally (see
agent_common/knowledge_base.py).

The file holds one entry per customer (`Customer ID: CUST001`), each with
browsing sessions that start `- Date: 2024-11-12, Session Start: 13:25`.
"""

import logging
import re
from functools import lru_cache
from typing import Any, Dict, List

from agent_common import knowledge_base
from agent_common.knowledge_base import BM25Index, Document

logger = logging.getLogger(__name__)

BROWSING_HISTORY = "personalization"
SOURCE = "Browsing History Knowledge Base"

_SESSION_START = re.compile(r"^- Date:", re.MULTILINE)
_SESSION_TIME = re.compile(r"Date:\s*(\d{4}-\d{2}-\d{2}),\s*Session Start:\s*(\d{1,2}:\d{2})")
_CATEGORY = re.compile(r"Category:\s*(.+?)\s*$", re.MULTILINE)


@lru_cache(maxsize=None)
def _sessions() -> tuple[Dict[str, Any], ...]:
    """Every browsing session in the file, in file order."""
    sessions = []
    for customer in knowledge_base.load_documents(BROWSING_HISTORY):
        customer_id = customer.fields.get("Customer ID", "").strip()
        parts = _SESSION_START.split(customer.text)[1:]
        for n, part in enumerate(parts, start=1):
            text = "- Date:" + part.rstrip()
            when = _SESSION_TIME.search(text)
            category = _CATEGORY.search(text)
            sessions.append({
                "session_id": f"{customer_id.lower()}_session_{n}",
                "customer_id": customer_id.lower(),
                "content": f"Customer ID: {customer_id}\n{text}",
                "timestamp": f"{when.group(1)}T{when.group(2).zfill(5)}:00" if when else None,
                "category": category.group(1) if category else None,
            })
    return tuple(sessions)


@lru_cache(maxsize=None)
def _session_index() -> BM25Index:
    return BM25Index([Document(id=s["session_id"], title=s["customer_id"], text=s["content"]) for s in _sessions()])


async def search_browsing_history(customer_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """One customer's browsing sessions, most recent first. Unknown customers have none."""
    wanted = customer_id.strip().lower()
    sessions = [s for s in _sessions() if s["customer_id"] == wanted]
    sessions.sort(key=lambda s: s["timestamp"] or "", reverse=True)
    results = [
        {
            "session_id": s["session_id"],
            "content": s["content"],
            "timestamp": s["timestamp"],
            "relevance_score": 1.0,
            "source": SOURCE,
            "customer_id": s["customer_id"],
        }
        for s in sessions[:limit]
    ]
    logger.info(f"Found {len(results)} browsing sessions for customer: {customer_id}")
    return results


async def search_customer_behavior_patterns(query: str, limit: int = 5) -> List[Dict[str, Any]]:
    """
    Browsing sessions that match the query, best first. Like the Bedrock
    search it replaces, it looks through every customer's sessions: each
    result names its customer, so callers can keep only the one they serve.
    """
    hits = _session_index().search(query, limit)
    if not hits:
        return []
    by_id = {s["session_id"]: s for s in _sessions()}
    best = hits[0][1]
    results = [
        {
            "pattern_type": "browsing_session",
            "content": doc.text,
            "relevance_score": round(score / best, 3),
            "source": SOURCE,
            "customer_segment": (by_id[doc.id]["category"] or "general").lower(),
            "customer_id": by_id[doc.id]["customer_id"],
        }
        for doc, score in hits
    ]
    logger.info(f"Found {len(results)} browsing sessions matching: {query}")
    return results

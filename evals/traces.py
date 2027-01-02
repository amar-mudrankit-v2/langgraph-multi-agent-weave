"""Read one conversation turn back from Weave and summarise it for the scorers.

The reply alone can't show what happened: tool calls run inside the sub-agent
services. Every service sends its spans to Weave, joined into one trace per
turn, so the harness reads the turn from Weave's Agents API by conversation ID.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any

import httpx

AGENTS_API = os.getenv("WEAVE_AGENTS_API", "https://trace.wandb.ai")
ROUTING_ATTRIBUTE = "routing.selected_agents"
# Tools whose results list knowledge-base entries
# How often to ask Weave whether a turn's spans have all arrived
POLL_SECONDS = 3.0
RETRIEVAL_TOOLS = frozenset({
    "search_faq", "search_guides", "search_product_help", "search_category_help", "search_comprehensive",
})


def _auth() -> httpx.BasicAuth | None:
    key = os.getenv("WANDB_API_KEY")
    return httpx.BasicAuth("api", key) if key else None


async def fetch_spans(client: httpx.AsyncClient, project: str, conversation_id: str) -> list[dict[str, Any]]:
    """Every span of a conversation, with messages, tool calls and costs."""
    response = await client.post(
        f"{AGENTS_API}/agents/spans/query",
        json={
            "project_id": project,
            "limit": 1000,
            "include_details": True,
            "include_costs": True,
            "custom_attr_columns": [{"source": "custom_attrs_string", "key": ROUTING_ATTRIBUTE}],
            "query": {"$expr": {"$eq": [{"$getField": "conversation_id"}, {"$literal": conversation_id}]}},
        },
        auth=_auth(),
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["spans"]


def last_turn(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The spans of the conversation's latest turn (one trace per turn)."""
    roots = [s for s in spans if not s.get("parent_span_id")]
    if not roots:
        return []
    trace_id = max(roots, key=lambda s: s["started_at"])["trace_id"]
    return [s for s in spans if s["trace_id"] == trace_id]


async def wait_for_turn(
    client: httpx.AsyncClient, project: str, conversation_id: str, turns: int,
    *, timeout: float = 90.0, poll: float | None = None,
) -> list[dict[str, Any]]:
    """The spans of the last turn, once they have all arrived.

    Each service sends its spans in batches every few seconds, so a trace fills
    in over time. Wait until the conversation has all its turns, the last one
    has ended, and its span count stops changing between two polls.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    previous = -1
    while True:
        spans = await fetch_spans(client, project, conversation_id)
        roots = [s for s in spans if not s.get("parent_span_id")]
        turn = last_turn(spans)
        complete = len(roots) >= turns and all(r.get("ended_at") for r in roots)
        if complete and len(turn) == previous:
            return turn
        previous = len(turn) if complete else -1
        if asyncio.get_running_loop().time() > deadline:
            return turn
        await asyncio.sleep(POLL_SECONDS if poll is None else poll)


def _arguments(span: dict[str, Any]) -> dict[str, Any]:
    try:
        value = json.loads(span.get("tool_call_arguments") or "{}")
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def entry_ranks(result: str) -> list[str]:
    """Knowledge-base Issue IDs in a search result, in the order returned."""
    ids: list[str] = []
    for found in re.findall(r"Issue ID:\s*([A-Z]{2}\d{3})", result or ""):
        if found not in ids:
            ids.append(found)
    return ids


def summarize(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """What the scorers need from a turn's spans, as plain data."""
    if not spans:
        return {"found": False}
    root = next((s for s in spans if not s.get("parent_span_id")), None)
    chats = [s for s in spans if s.get("operation_name") == "chat"]
    tools = [s for s in sorted(spans, key=lambda s: s["started_at"]) if s.get("operation_name") == "execute_tool"]
    selected = (root or {}).get("custom_attrs_string", {}).get(ROUTING_ATTRIBUTE)
    return {
        "found": root is not None,
        "agent_version": (root or {}).get("agent_version"),
        "selected_agents": sorted(a for a in (selected or "").split(",") if a),
        # Sub-agent spans: every invoke_agent span except the supervisor's turn
        "called_agents": sorted({
            s["agent_name"] for s in spans
            if s.get("operation_name") == "invoke_agent" and s.get("parent_span_id") and s.get("agent_name")
        }),
        "tool_calls": [
            {
                "agent": s.get("agent_name"),
                "name": s.get("tool_name"),
                "arguments": _arguments(s),
                "entries": entry_ranks(s.get("tool_call_result") or "") if s.get("tool_name") in RETRIEVAL_TOOLS else [],
                # What the tool returned: the evidence the faithfulness judge checks the answer against
                "result": s.get("tool_call_result") or "",
            }
            for s in tools
        ],
        "errors": sorted({s.get("error_type") or "error" for s in spans if s.get("status_code") == "ERROR"}),
        "finish_reasons": sorted({r for s in chats for r in s.get("finish_reasons") or []}),
        "model_calls": len(chats),
        "span_count": len(spans),
        "input_tokens": sum(s.get("input_tokens") or 0 for s in chats),
        "output_tokens": sum(s.get("output_tokens") or 0 for s in chats),
        "cost_usd": round(sum(s.get("total_cost_usd") or 0.0 for s in chats), 6),
    }

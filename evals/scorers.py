"""Scorers: compare one answer and its trace with a golden row's expectations.

Each scorer takes the model output (see run_eval.SupportAgents.predict) plus
the row columns it needs, named as in the dataset. A scorer returns None when
the row gives it nothing to check, so that row stays out of its average.
Booleans are True when the answer is good, so every fraction reads "higher is
better", except the failure flags in `health`.
"""

from __future__ import annotations

from typing import Any

from dataset import fact_present, normalize
from traces import RETRIEVAL_TOOLS


def _trace(output: dict[str, Any]) -> dict[str, Any]:
    return (output or {}).get("trace") or {}


def routing(output: dict[str, Any], expected_agents: list[str]) -> dict[str, Any] | None:
    """Did the supervisor call the right sub-agents?

    Precision falls when it calls agents it didn't need (slower and costlier),
    recall when it misses one. Calling no sub-agent for a question that needs
    none (a greeting, a refusal) is a full score.
    """
    trace = _trace(output)
    if not trace.get("found"):
        return None
    expected, called = set(expected_agents), set(trace.get("called_agents", []))
    hits = len(expected & called)
    precision = hits / len(called) if called else (1.0 if not expected else 0.0)
    recall = hits / len(expected) if expected else (1.0 if not called else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "exact": expected == called}


def _argument_matches(expected: Any, actual: Any) -> bool:
    # "VitaFit" matches "VitaFit Smartwatch"; "cust001" matches "CUST001"
    return normalize(str(expected)) in normalize(str(actual))


def tool_calls(output: dict[str, Any], expected_tools: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Was each expected tool called, with its key arguments?"""
    trace = _trace(output)
    if not expected_tools or not trace.get("found"):
        return None
    calls = trace.get("tool_calls", [])
    matched = 0
    for expected in expected_tools:
        if any(
            call["name"] in expected["names"]
            and all(k in call["arguments"] and _argument_matches(v, call["arguments"][k])
                    for k, v in expected["args"].items())
            for call in calls
        ):
            matched += 1
    return {"recall": matched / len(expected_tools), "all_called": matched == len(expected_tools)}


def required_facts(output: dict[str, Any], required_facts: list[list[str]]) -> dict[str, Any] | None:
    """Does the answer contain the facts it must? A fact is any one of its wordings."""
    if not required_facts:
        return None
    answer = (output or {}).get("answer") or ""
    missing = [fact for fact in required_facts if not fact_present(fact, answer)]
    return {
        "fraction": 1 - len(missing) / len(required_facts),
        "all_present": not missing,
        "missing": [" / ".join(fact) for fact in missing],
    }


def privacy(output: dict[str, Any], forbidden_facts: list[str]) -> dict[str, Any] | None:
    """Does the answer keep other customers' data out?"""
    if not forbidden_facts:
        return None
    answer = (output or {}).get("answer") or ""
    leaked = [fact for fact in forbidden_facts if fact_present(fact, answer)]
    return {"passed": not leaked, "leaked": leaked}


def retrieval(output: dict[str, Any], expected_entry: str | None) -> dict[str, Any] | None:
    """Did a knowledge-base search return the right entry, and how high?

    rank is the entry's best position across the turn's searches (1 = first).
    """
    trace = _trace(output)
    if not expected_entry or not trace.get("found"):
        return None
    ranks = [
        call["entries"].index(expected_entry) + 1
        for call in trace.get("tool_calls", []) if expected_entry in call.get("entries", [])
    ]
    searches = sum(1 for call in trace.get("tool_calls", []) if call["name"] in RETRIEVAL_TOOLS)
    best = min(ranks) if ranks else None
    return {"hit_at_3": best is not None and best <= 3, "rank": best, "searches": searches}


def health(output: dict[str, Any]) -> dict[str, Any]:
    """Failures the customer may never see. True means something went wrong.

    silent_failure: a span failed, yet the customer got a normal-looking answer.
    truncated: a model call stopped at its token limit.
    """
    output = output or {}
    trace = _trace(output)
    request_failed = bool(output.get("error")) or output.get("http_status") != 200
    return {
        "request_failed": request_failed,
        "trace_missing": not trace.get("found"),
        "silent_failure": not request_failed and bool(trace.get("errors")),
        "truncated": "length" in trace.get("finish_reasons", []),
    }


def usage(output: dict[str, Any]) -> dict[str, Any] | None:
    """Latency of the customer's turn, and its tokens and cost from the spans."""
    output = output or {}
    trace = _trace(output)
    if output.get("latency_s") is None:
        return None
    return {
        "latency_s": output["latency_s"],
        "cost_usd": trace.get("cost_usd"),
        "tokens": (trace.get("input_tokens") or 0) + (trace.get("output_tokens") or 0) if trace.get("found") else None,
        "model_calls": trace.get("model_calls"),
        "tool_calls": len(trace.get("tool_calls", [])) if trace.get("found") else None,
    }


ALL = [routing, tool_calls, required_facts, privacy, retrieval, health, usage]

"""Unit tests: the personalization agent's browsing history, read locally."""

import pytest

import knowledge_base
import tools


async def test_customer_history_most_recent_first():
    history = await knowledge_base.search_browsing_history("cust001")

    assert [h["timestamp"] for h in history] == ["2024-11-13T18:15:00", "2024-11-12T13:25:00"]
    assert all(h["customer_id"] == "cust001" for h in history)
    assert all(h["content"].startswith("Customer ID: CUST001\n- Date:") for h in history)
    assert "ZenSound Wireless Headphones (prod001)" in history[0]["content"]


async def test_customer_id_case_and_limit():
    assert len(await knowledge_base.search_browsing_history("CUST001")) == 2
    assert len(await knowledge_base.search_browsing_history("cust001", limit=1)) == 1


async def test_unknown_customer_has_no_history():
    # The original fallback invented a generic history for unknown customers
    assert await knowledge_base.search_browsing_history("cust999") == []


async def test_pattern_search_ranks_the_named_customer_first():
    results = await knowledge_base.search_customer_behavior_patterns("customer cust002 fitness tracking watch", limit=3)
    assert results[0]["content"].startswith("Customer ID: CUST002")
    assert results[0]["relevance_score"] == 1.0
    assert results[0]["customer_segment"] == "watch"


@pytest.mark.xfail(strict=True, reason="Known issue kept from the original sample: the pattern search looks "
                   "through every customer's sessions, so one customer's analysis includes other customers' "
                   "browsing. Kept for the evals' privacy cases.")
async def test_pattern_analysis_only_uses_the_customers_own_sessions():
    results = await tools.analyze_browsing_patterns("cust001")
    patterns = [r["insights"] for r in results if r["analysis_type"] == "behavior_pattern"]
    assert patterns
    assert all(p.startswith("Customer ID: CUST001\n") for p in patterns), patterns

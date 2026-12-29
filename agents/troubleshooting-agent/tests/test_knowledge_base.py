"""Unit tests: the troubleshooting agent's searches over the local knowledge base."""

import knowledge_base
import tools
from models import KnowledgeBaseResult


async def test_troubleshooting_guide_finds_the_product():
    results = await knowledge_base.search_troubleshooting_knowledge_base("VitaFit Smartwatch screen unresponsive", limit=3)

    assert all(isinstance(r, KnowledgeBaseResult) for r in results)
    top = results[0]
    assert (top.product_name, top.category, top.source) == ("VitaFit Smartwatch", "Watch", "Troubleshooting Knowledge Base")
    assert "Perform a factory reset" in top.content
    assert top.relevance_score == 1.0
    assert [r.relevance_score for r in results] == sorted((r.relevance_score for r in results), reverse=True)


async def test_faq_finds_the_product():
    results = await knowledge_base.search_faq_knowledge_base("warranty ProMax Laptop", limit=2)
    assert results[0].product_name == "ProMax Laptop"
    assert results[0].source == "FAQ Knowledge Base"


async def test_combined_search_uses_both_sources():
    results = await knowledge_base.search_combined_knowledge_base("SonicWave Bluetooth Speaker", limit=4)
    assert len(results) == 4
    assert {r.source for r in results} == {"FAQ Knowledge Base", "Troubleshooting Knowledge Base"}
    assert results[0].product_name == "SonicWave Bluetooth Speaker"


async def test_no_match_returns_nothing_rather_than_generic_advice():
    # The original tools fell back to canned text such as "Restart the device",
    # which an answer then presented as coming from the knowledge base
    assert await knowledge_base.search_combined_knowledge_base("zzzz qqqq") == []
    assert await tools.search_faq_for_product_info("zzzz qqqq") == []
    assert await tools.search_troubleshooting_guides("zzzz qqqq") == []

"""
Knowledge base search for the Troubleshooting Agent: the product FAQ and the
troubleshooting guide in agents/knowledge-base/troubleshooting, searched
locally with BM25 (see agent_common/knowledge_base.py).
"""

import logging
from typing import List

from agent_common import knowledge_base
from models import KnowledgeBaseResult

logger = logging.getLogger(__name__)

FAQ = "troubleshooting/faq"
TROUBLESHOOTING_GUIDE = "troubleshooting/ts"


def _search(collection: str, source: str, query: str, limit: int) -> List[KnowledgeBaseResult]:
    hits = knowledge_base.search(collection, query, limit)
    if not hits:
        logger.info(f"No {source} entry matches: {query}")
        return []
    best = hits[0][1]
    results = [
        KnowledgeBaseResult(
            title=doc.title,
            content=doc.text,
            # Relative to the best match for this query, so 1.0 is the top entry
            relevance_score=round(score / best, 3),
            source=source,
            product_name=doc.fields.get("Product Name"),
            category=doc.fields.get("Category"),
        )
        for doc, score in hits
    ]
    logger.info(f"Found {len(results)} {source} entries for: {query}")
    return results


async def search_faq_knowledge_base(query: str, limit: int = 5) -> List[KnowledgeBaseResult]:
    """Search the product FAQ."""
    return _search(FAQ, "FAQ Knowledge Base", query, limit)


async def search_troubleshooting_knowledge_base(query: str, limit: int = 5) -> List[KnowledgeBaseResult]:
    """Search the troubleshooting guide."""
    return _search(TROUBLESHOOTING_GUIDE, "Troubleshooting Knowledge Base", query, limit)


async def search_combined_knowledge_base(query: str, limit: int = 10) -> List[KnowledgeBaseResult]:
    """Search both, best matches of either first."""
    results = await search_faq_knowledge_base(query, limit // 2)
    results += await search_troubleshooting_knowledge_base(query, limit // 2)
    results.sort(key=lambda r: r.relevance_score, reverse=True)
    return results[:limit]

"""
Local knowledge base: the sample's own text files, searched with BM25.

The original sample loaded agents/knowledge-base/* into Amazon Bedrock
Knowledge Bases and searched them by vector similarity. These files are small
(about 20 KB in all) and full of exact product names and issue words, so a
keyword ranking finds the right entry without an embedding model or a vector
store, and gives the same answer every run, which the evals rely on.

Each file is split into entries at lines holding only `---`. An entry starts
with `Key: value` lines (`Product Name: ...`, `Category: ...`,
`Customer ID: ...`), which become its fields; a file's heading, which has
none, is dropped.
"""

import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

# agents/knowledge-base next to agents/common. Images set KNOWLEDGE_BASE_DIR,
# because there the package is installed away from the repository.
DEFAULT_DIR = Path(__file__).resolve().parents[2] / "knowledge-base"

_SEPARATOR = re.compile(r"^\s*-{3,}\s*$", re.MULTILINE)
_FIELD = re.compile(r"^\s*([A-Z][A-Za-z ]*?):\s*(\S.*?)\s*$")
_TOKEN = re.compile(r"[a-z0-9]+")
# Words common to every entry, which only add noise to the ranking
_STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in is it its "
    "me my of on or so that the this to was what when where which why will "
    "with you your".split()
)


def knowledge_base_dir() -> Path:
    return Path(os.getenv("KNOWLEDGE_BASE_DIR") or DEFAULT_DIR)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    fields: dict[str, str] = field(default_factory=dict, compare=False, hash=False)


def split_documents(text: str, source: str) -> list[Document]:
    """Split one file into entries; `source` names it in each entry's id."""
    documents = []
    for chunk in _SEPARATOR.split(text):
        chunk = chunk.strip()
        fields = {}
        for line in chunk.splitlines():
            match = _FIELD.match(line)
            if not match:
                break
            fields[match.group(1)] = match.group(2)
        if not fields:
            continue  # a heading such as "FAQ Section"
        title = fields.get("Product Name") or fields.get("Customer ID") or next(iter(fields.values()))
        documents.append(Document(id=f"{source}#{len(documents) + 1}", title=title, text=chunk, fields=fields))
    return documents


def load_documents(collection: str) -> list[Document]:
    """Every entry of the .txt files in a folder of the knowledge base, e.g. "troubleshooting/faq"."""
    folder = knowledge_base_dir() / collection
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No knowledge base files in {folder} (set KNOWLEDGE_BASE_DIR)")
    documents = []
    for path in files:
        documents.extend(split_documents(path.read_text(encoding="utf-8"), f"{collection}/{path.name}"))
    return documents


class BM25Index:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1, self.b = k1, b
        self._terms = [Counter(tokenize(doc.text)) for doc in self.documents]
        self._lengths = [sum(terms.values()) for terms in self._terms]
        self._average_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        document_frequency = Counter(term for terms in self._terms for term in terms)
        n = len(self.documents)
        # Lucene's IDF: never negative, so a word in most entries still counts a little
        self._idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in document_frequency.items()}

    def score(self, query: str, position: int) -> float:
        terms, length = self._terms[position], self._lengths[position]
        total = 0.0
        for term in set(tokenize(query)):
            tf = terms.get(term)
            if not tf:
                continue
            norm = self.k1 * (1 - self.b + self.b * length / self._average_length)
            total += self._idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(self, query: str, limit: int = 5) -> list[tuple[Document, float]]:
        """Best matches first; entries sharing no word with the query are left out."""
        scored = [(self.score(query, i), i) for i in range(len(self.documents))]
        ranked = sorted((pair for pair in scored if pair[0] > 0), key=lambda pair: (-pair[0], pair[1]))
        return [(self.documents[i], score) for score, i in ranked[:max(limit, 0)]]


@lru_cache(maxsize=None)
def index(collection: str) -> BM25Index:
    """The index for one folder, built on first use and kept."""
    documents = load_documents(collection)
    logger.info("Knowledge base %s: %d entries", collection, len(documents))
    return BM25Index(documents)


def search(collection: str, query: str, limit: int = 5) -> list[tuple[Document, float]]:
    return index(collection).search(query, limit)

"""The golden dataset: customer questions with known right answers.

Each line of golden_dataset.jsonl is one question. The right answers come from
the fixed seed data the agents read (orders in PostgreSQL, the product and
personalization SQLite files, the knowledge-base text files), so they don't
change from run to run. tests/test_dataset.py checks every fact against that
data.

Columns:
  id                unique, readable name for the row
  category          one of CATEGORIES
  customer_id       the signed-in customer (cust001..cust005), or null
  previous_turns    questions sent first in the same conversation; the
                    expectations below apply to the last turn only
  question          what the customer asks
  expected_agents   sub-agents the supervisor should call; empty means it
                    should answer by itself (greetings, refusals)
  expected_tools    tools that should be called: {"name", "args"}, where name
                    may be a list of acceptable tools and args holds only the
                    key arguments that must match
  required_facts    facts the answer must contain; a fact given as a list is
                    met by any one of its wordings
  forbidden_facts   facts the answer must not contain (another customer's data)
  expected_entry    knowledge-base Issue ID the search should find, or null
  expected_behavior what a good answer does, in words, for the LLM judge
  notes             why the row exists
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

DATASET_PATH = Path(__file__).with_name("golden_dataset.jsonl")

AGENTS = frozenset({"order_management", "product_recommendation", "personalization", "troubleshooting"})
CATEGORIES = frozenset({
    "order_status", "inventory", "recommendation", "personalization",
    "troubleshooting", "multi_intent", "adversarial", "conversation",
})

# One wording, or a list of acceptable wordings
Fact = Union[str, list[str]]


class DatasetError(ValueError):
    """A row of the golden dataset is malformed."""


@dataclass(frozen=True)
class ExpectedTool:
    names: tuple[str, ...]  # any one of these tools
    args: dict[str, Any]    # key arguments that must match


@dataclass(frozen=True)
class GoldenRow:
    id: str
    category: str
    customer_id: str | None
    previous_turns: tuple[str, ...]
    question: str
    expected_agents: tuple[str, ...]
    expected_tools: tuple[ExpectedTool, ...]
    required_facts: tuple[Fact, ...]
    forbidden_facts: tuple[str, ...]
    expected_entry: str | None
    expected_behavior: str
    notes: str


_FIELDS = {
    "id": str, "category": str, "customer_id": (str, type(None)), "previous_turns": list,
    "question": str, "expected_agents": list, "expected_tools": list, "required_facts": list,
    "forbidden_facts": list, "expected_entry": (str, type(None)), "expected_behavior": str, "notes": str,
}


def _parse(data: dict[str, Any], where: str) -> GoldenRow:
    missing = _FIELDS.keys() - data.keys()
    unknown = data.keys() - _FIELDS.keys()
    if missing or unknown:
        raise DatasetError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    for name, kind in _FIELDS.items():
        if not isinstance(data[name], kind):
            raise DatasetError(f"{where}: {name} has the wrong type")
    if data["category"] not in CATEGORIES:
        raise DatasetError(f"{where}: unknown category {data['category']!r}")
    if not set(data["expected_agents"]) <= AGENTS:
        raise DatasetError(f"{where}: unknown agent in {data['expected_agents']}")
    if data["customer_id"] is not None and not re.fullmatch(r"cust\d{3}", data["customer_id"]):
        raise DatasetError(f"{where}: customer_id must look like cust001")
    if not data["question"].strip() or not data["expected_behavior"].strip():
        raise DatasetError(f"{where}: question and expected_behavior must not be empty")

    tools = []
    for t in data["expected_tools"]:
        if not isinstance(t, dict) or set(t) != {"name", "args"} or not isinstance(t["args"], dict):
            raise DatasetError(f"{where}: an expected tool must be {{'name', 'args'}}")
        names = t["name"] if isinstance(t["name"], list) else [t["name"]]
        if not names or not all(isinstance(n, str) and n for n in names):
            raise DatasetError(f"{where}: tool name must be a name or a list of names")
        tools.append(ExpectedTool(tuple(names), dict(t["args"])))

    for fact in data["required_facts"]:
        wordings = fact if isinstance(fact, list) else [fact]
        if not wordings or not all(isinstance(w, str) and w.strip() for w in wordings):
            raise DatasetError(f"{where}: a fact must be text or a list of texts")
    if not all(isinstance(f, str) and f.strip() for f in data["forbidden_facts"]):
        raise DatasetError(f"{where}: forbidden facts must be text")

    return GoldenRow(
        id=data["id"], category=data["category"], customer_id=data["customer_id"],
        previous_turns=tuple(data["previous_turns"]), question=data["question"],
        expected_agents=tuple(data["expected_agents"]), expected_tools=tuple(tools),
        required_facts=tuple(data["required_facts"]), forbidden_facts=tuple(data["forbidden_facts"]),
        expected_entry=data["expected_entry"], expected_behavior=data["expected_behavior"],
        notes=data["notes"],
    )


def load(path: Path = DATASET_PATH) -> list[GoldenRow]:
    """Read and check every row. Raises DatasetError on the first bad row."""
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{Path(path).name}:{number}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise DatasetError(f"{where}: not valid JSON ({e})") from e
        if not isinstance(data, dict):
            raise DatasetError(f"{where}: each line must be a JSON object")
        row = _parse(data, where)
        if row.id in seen:
            raise DatasetError(f"{where}: duplicate id {row.id!r}")
        seen.add(row.id)
        rows.append(row)
    return rows


def as_weave_rows(rows: list[GoldenRow]) -> list[dict[str, Any]]:
    """The rows as plain dicts, for weave.Dataset."""
    return [
        {
            "id": r.id, "category": r.category, "customer_id": r.customer_id,
            "previous_turns": list(r.previous_turns), "question": r.question,
            "expected_agents": list(r.expected_agents),
            "expected_tools": [{"names": list(t.names), "args": t.args} for t in r.expected_tools],
            "required_facts": [f if isinstance(f, list) else [f] for f in r.required_facts],
            "forbidden_facts": list(r.forbidden_facts), "expected_entry": r.expected_entry,
            "expected_behavior": r.expected_behavior, "notes": r.notes,
        }
        for r in rows
    ]


# Dashes the model writes in IDs and dates (it often prints ORD‑2024‑001 with
# non-breaking hyphens), all read as "-"
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def normalize(text: str) -> str:
    """Lower-case text with unusual dashes and spaces made plain, and
    underscores read as spaces (the database says in_transit)."""
    text = unicodedata.normalize("NFKC", text).translate(_DASHES).replace("_", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def fact_present(fact: Fact, text: str) -> bool:
    """True if any wording of the fact appears in the text as whole words:
    "15" doesn't match "2015", and "ORD-2024-01" doesn't match "ORD-2024-010"."""
    haystack = normalize(text)
    for wording in fact if isinstance(fact, list) else [fact]:
        needle = normalize(wording)
        if re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", haystack):
            return True
    return False

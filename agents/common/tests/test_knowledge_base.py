"""Unit tests: splitting the knowledge base files and ranking entries with BM25."""

import pytest

from agent_common import knowledge_base
from agent_common.knowledge_base import BM25Index, Document, split_documents, tokenize


@pytest.fixture(autouse=True)
def fresh_index(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_BASE_DIR", raising=False)
    knowledge_base.index.cache_clear()
    yield
    knowledge_base.index.cache_clear()


def doc(n, text):
    return Document(id=str(n), title=str(n), text=text)


# --- splitting ---------------------------------------------------------------

SAMPLE = """FAQ Section

---

Product Name: ZenSound Wireless Headphones
Category: Headphones
Common Problems:
1. Bluetooth connection issues

---

Product Name: VitaFit Smartwatch
Category: Watch
"""


def test_entries_split_at_separators_and_heading_dropped():
    documents = split_documents(SAMPLE, "faq.txt")

    assert [d.title for d in documents] == ["ZenSound Wireless Headphones", "VitaFit Smartwatch"]
    assert [d.id for d in documents] == ["faq.txt#1", "faq.txt#2"]
    assert "Bluetooth connection issues" in documents[0].text


def test_fields_are_the_leading_key_value_lines():
    first = split_documents(SAMPLE, "faq.txt")[0]
    # "Common Problems:" has no value, so the fields end there
    assert first.fields == {"Product Name": "ZenSound Wireless Headphones", "Category": "Headphones"}


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the Warranty for VitaFit-2?") == ["warranty", "vitafit", "2"]


# --- ranking -------------------------------------------------------------------

def test_more_occurrences_rank_higher():
    index = BM25Index([doc(1, "battery screen"), doc(2, "battery battery"), doc(3, "screen screen")])
    assert [d.id for d, _ in index.search("battery")] == ["2", "1"]


def test_longer_entries_count_each_word_less():
    index = BM25Index([doc(1, "battery drains fast when the screen stays bright"), doc(2, "battery drains"), doc(3, "screen")])
    assert [d.id for d, _ in index.search("battery")] == ["2", "1"]


def test_rare_word_outweighs_common_word():
    corpus = [doc(1, "speaker bluetooth"), doc(2, "speaker firmware"), doc(3, "speaker"), doc(4, "speaker")]
    index = BM25Index(corpus)
    # "speaker" is in every entry, "firmware" in one
    assert index.search("speaker firmware")[0][0].id == "2"


def test_entries_without_a_query_word_are_left_out():
    index = BM25Index([doc(1, "battery"), doc(2, "screen")])
    assert [d.id for d, _ in index.search("battery")] == ["1"]
    assert index.search("nothing matches") == []
    assert index.search("") == []


def test_limit_and_ties_keep_file_order():
    index = BM25Index([doc(n, "reset") for n in range(1, 6)])
    assert [d.id for d, _ in index.search("reset", limit=3)] == ["1", "2", "3"]
    assert index.search("reset", limit=0) == []


def test_empty_index():
    assert BM25Index([]).search("anything") == []


# --- the sample's files ----------------------------------------------------------

def test_sample_files_load():
    faq = knowledge_base.load_documents("troubleshooting/faq")
    guide = knowledge_base.load_documents("troubleshooting/ts")
    history = knowledge_base.load_documents("personalization")

    assert len(faq) == len(guide) == 14
    assert {d.title for d in faq} == {d.title for d in guide}
    assert all({"Product Name", "Category"} <= d.fields.keys() for d in faq + guide)
    assert len(history) == 16
    assert all(d.fields["Customer ID"].startswith("CUST") for d in history)


@pytest.mark.parametrize("collection, query, expected", [
    ("troubleshooting/ts", "VitaFit Smartwatch screen is unresponsive", "VitaFit Smartwatch"),
    ("troubleshooting/ts", "SonicWave speaker won't turn on", "SonicWave Bluetooth Speaker"),
    ("troubleshooting/ts", "Nova 5G phone overheating", "Nova 5G Smartphone"),
    ("troubleshooting/faq", "warranty on the ProMax Laptop", "ProMax Laptop"),
])
def test_named_product_is_the_top_match(collection, query, expected):
    top, _score = knowledge_base.search(collection, query, limit=1)[0]
    assert top.title == expected


def test_directory_comes_from_the_setting(tmp_path, monkeypatch):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.txt").write_text("Product Name: Gadget\nCategory: Misc\n\nReboot it.\n")
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(tmp_path))

    assert [d.title for d, _ in knowledge_base.search("notes", "reboot")] == ["Gadget"]


def test_missing_directory_names_the_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("KNOWLEDGE_BASE_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="KNOWLEDGE_BASE_DIR"):
        knowledge_base.load_documents("troubleshooting/faq")

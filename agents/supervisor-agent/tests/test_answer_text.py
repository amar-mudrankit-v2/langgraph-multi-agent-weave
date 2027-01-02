"""Unit tests: the supervisor passes on each sub-agent's answer as text.

In v1, a troubleshooting or personalization answer reached the customer as a
Python dict ("Based on my analysis: {'solutions': [], ...}"), because only the
order and product agents answer in a "response" field.
"""

from agent import answer_text


def test_response_field_is_the_answer():
    assert answer_text({"response": "Your order ships tomorrow.", "confidence_score": 0.9}) == (
        "Your order ships tomorrow.")


def test_older_answer_fields_are_read_before_anything_else():
    assert answer_text({"solutions": [], "issue_analysis": "Perform a factory reset."}) == (
        "Perform a factory reset.")
    assert answer_text({"customer_profile": None, "personalization_summary": "You like watches."}) == (
        "You like watches.")


def test_a_graph_state_gives_its_last_message():
    assert answer_text({"messages": [{"content": "first"}, {"content": "last"}]}) == "last"


def test_never_the_raw_dict():
    text = answer_text({"solutions": [], "confidence_score": 0.5})
    assert "{" not in text and "solutions" not in text

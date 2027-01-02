"""Unit tests: the customer gets the agent's whole answer.

The v1 eval found it cut to 500 characters whenever the structured summary
failed, and passed on as a Python dict.
"""

import pytest
from langchain_core.messages import AIMessage

from models import PersonalizationRequest


@pytest.fixture
async def agent(monkeypatch, tmp_path):
    # The database is built when the agent starts, as main.py does; the file
    # is gitignored, so build a fresh one
    import database
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "personalization.db")
    await database.initialize_database()
    monkeypatch.setenv("LLM_PROVIDER", "wandb")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    import config as config_module
    monkeypatch.setattr(config_module.config, "enable_session_persistence", False)
    from agent import PersonalizationAgent
    return PersonalizationAgent()


class FakeGraph:
    def __init__(self, state):
        self.state = state

    async def ainvoke(self, *args, **kwargs):
        return self.state


LONG_ANSWER = "You often look at the SonicWave speaker. " * 20 + "You might like the ThunderBolt Speaker."


async def test_whole_answer_when_the_structured_summary_fails(agent):
    agent.graph = FakeGraph({"messages": [AIMessage(content=LONG_ANSWER)], "structured_output": None})
    response = await agent.process_request(PersonalizationRequest(customer_id="cust003", query="Suggest something"))
    assert len(LONG_ANSWER) > 500
    assert response["response"] == LONG_ANSWER
    assert response["personalization_summary"] == LONG_ANSWER


@pytest.mark.parametrize("tool, shows", [
    # Each of these showed the model nothing in v1: a crash, "N/A", or "Page: 0s on Unknown date"
    ("get_profile", ["Location: san francisco", "Preferred brand: apple", "Loyalty tier: gold"]),
    ("get_preferences", ["Preferred category: computer", "Price range: high"]),
    ("analyze_demographics", ["Age: 28", "Young professional"]),
    ("get_browsing_behavior", ["ZenSound Wireless Headphones", "SonicWave Bluetooth Speaker", "ProMax Laptop"]),
    ("analyze_patterns", ["ProMax Laptop"]),
])
async def test_tools_show_the_model_the_customers_data(agent, tool, shows):
    tools = {t.name: t for t in agent.tools}
    result = await tools[tool].ainvoke({"customer_id": "cust001"})
    for fact in shows:
        assert fact in result, (fact, result)
    assert "N/A" not in result and "Error" not in result


async def test_pattern_analysis_shows_no_other_customers_browsing(agent):
    tools = {t.name: t for t in agent.tools}
    result = await tools["analyze_patterns"].ainvoke({"customer_id": "cust001"})
    assert "Customer ID: CUST001" in result
    assert "Customer ID: CUST0" not in result.replace("Customer ID: CUST001", "")

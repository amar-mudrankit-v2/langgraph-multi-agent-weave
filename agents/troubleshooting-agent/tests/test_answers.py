"""Unit tests: the model sees whole guide entries, and the customer gets the whole answer.

The v1 eval found both cut: each search result showed the model only the first
100 characters of a guide entry (before the fix), and the answer was cut to
500 characters whenever the structured summary failed.
"""

import pytest
from langchain_core.messages import AIMessage

from models import TroubleshootingRequest


@pytest.fixture
def agent(monkeypatch):
    # Build the agent without a model call or a database
    monkeypatch.setenv("LLM_PROVIDER", "wandb")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    import config as config_module
    monkeypatch.setattr(config_module.config, "enable_session_persistence", False)
    from agent import TroubleshootingAgent
    return TroubleshootingAgent()


class FakeGraph:
    def __init__(self, state):
        self.state = state

    async def ainvoke(self, *args, **kwargs):
        return self.state


@pytest.mark.parametrize("tool, arguments", [
    ("search_guides", {"query": "VitaFit Smartwatch screen unresponsive"}),
    ("search_product_help", {"product_name": "VitaFit Smartwatch"}),
    ("search_comprehensive", {"query": "VitaFit Smartwatch screen unresponsive"}),
])
async def test_searches_show_the_model_the_fix(agent, tool, arguments):
    tools = {t.name: t for t in agent.tools}
    result = await tools[tool].ainvoke(arguments)
    # The fix comes well past the first 100 characters of the entry
    assert "Perform a factory reset" in result


LONG_ANSWER = "**VitaFit Smartwatch, screen unresponsive (SW001)**\n\n" + "Check the basics first. " * 40 + (
    "Then perform a factory reset, following the user manual.")


async def test_whole_answer_when_the_structured_summary_fails(agent):
    agent.graph = FakeGraph({"messages": [AIMessage(content=LONG_ANSWER)], "structured_output": None})
    response = await agent.process_request(TroubleshootingRequest(query="My VitaFit screen is frozen"))
    assert len(LONG_ANSWER) > 500
    assert response.response == LONG_ANSWER
    assert response.issue_analysis == LONG_ANSWER


async def test_answer_is_returned_alongside_the_structured_summary(agent):
    class Summary:
        solutions = []
        issue_analysis = "Unresponsive screen"
        confidence_score = 0.9
        escalation_needed = False

    agent.graph = FakeGraph({"messages": [AIMessage(content=LONG_ANSWER)], "structured_output": Summary()})
    response = await agent.process_request(TroubleshootingRequest(query="My VitaFit screen is frozen"))
    assert response.response == LONG_ANSWER
    assert response.issue_analysis == "Unresponsive screen"

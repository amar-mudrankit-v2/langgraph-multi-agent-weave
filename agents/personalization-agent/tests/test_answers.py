"""Unit tests: the customer gets the agent's whole answer.

The v1 eval found it cut to 500 characters whenever the structured summary
failed, and passed on as a Python dict.
"""

import pytest
from langchain_core.messages import AIMessage

from models import PersonalizationRequest


@pytest.fixture
def agent(monkeypatch):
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

"""Unit tests: choosing the chat model from settings. No model is called."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrockConverse
from langchain_openai import ChatOpenAI

from agent_common import llm as llm_module
from agent_common.llm import LLMConfigurationError, create_chat_model

AGENTS_DIR = Path(__file__).resolve().parents[2]

LLM_VARIABLES = (
    "LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL", "LLM_TIMEOUT", "LLM_MAX_RETRIES",
    "WANDB_API_KEY", "WANDB_PROJECT", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_EXECUTION_ENV",
)


@pytest.fixture
def env(monkeypatch):
    for var in LLM_VARIABLES:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def agent_config(**overrides):
    values = dict(
        llm_temperature=0.1,
        llm_max_tokens=500,
        bedrock_model_id="us.anthropic.claude-3-5-haiku-20241022-v1:0",
        aws_default_region="us-east-1",
        aws_credentials_profile=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def secret(value):
    return value.get_secret_value() if hasattr(value, "get_secret_value") else value


def test_wandb_inference_is_the_default(env):
    env.setenv("WANDB_API_KEY", "wb-key")
    llm = create_chat_model(agent_config())

    assert isinstance(llm, ChatOpenAI)
    assert llm.openai_api_base == "https://api.inference.wandb.ai/v1"
    assert llm.model_name == "openai/gpt-oss-120b"
    assert secret(llm.openai_api_key) == "wb-key"
    assert llm.temperature == 0.1
    assert llm.max_tokens == 500


def test_wandb_project_header_and_model(env):
    env.setenv("WANDB_API_KEY", "wb-key")
    env.setenv("WANDB_PROJECT", "my-team/fde-demo")
    env.setenv("LLM_MODEL", "Qwen/Qwen3.6-35B-A3B")
    llm = create_chat_model(agent_config())

    assert llm.default_headers == {"OpenAI-Project": "my-team/fde-demo"}
    assert llm.model_name == "Qwen/Qwen3.6-35B-A3B"


def test_openai_and_compatible_servers(env):
    env.setenv("LLM_PROVIDER", "openai")
    env.setenv("OPENAI_API_KEY", "oa-key")
    llm = create_chat_model(agent_config())
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "gpt-4.1-mini"
    assert secret(llm.openai_api_key) == "oa-key"

    # Any OpenAI-compatible server: vLLM, Ollama, OpenRouter, ...
    env.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    env.setenv("LLM_MODEL", "llama3.1")
    llm = create_chat_model(agent_config())
    assert llm.openai_api_base == "http://localhost:11434/v1"
    assert llm.model_name == "llama3.1"


def test_anthropic(env):
    env.setenv("LLM_PROVIDER", "anthropic")
    env.setenv("ANTHROPIC_API_KEY", "an-key")
    llm = create_chat_model(agent_config())

    assert isinstance(llm, ChatAnthropic)
    assert llm.model == "claude-haiku-5-5"
    assert secret(llm.anthropic_api_key) == "an-key"
    assert llm.max_tokens == 500


def test_bedrock_keeps_the_original_settings(env):
    env.setenv("LLM_PROVIDER", "bedrock")
    env.setenv("AWS_ACCESS_KEY_ID", "testing")
    env.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    llm = create_chat_model(agent_config())

    assert isinstance(llm, ChatBedrockConverse)
    assert llm.model_id == "us.anthropic.claude-3-5-haiku-20241022-v1:0"
    assert llm.region_name == "us-east-1"


def test_llm_api_key_overrides_provider_key(env):
    env.setenv("WANDB_API_KEY", "wb-key")
    env.setenv("LLM_API_KEY", "override")
    assert secret(create_chat_model(agent_config()).openai_api_key) == "override"


@pytest.mark.parametrize("provider, variable", [("wandb", "WANDB_API_KEY"), ("openai", "OPENAI_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_missing_key_is_a_clear_error(env, provider, variable):
    env.setenv("LLM_PROVIDER", provider)
    with pytest.raises(LLMConfigurationError, match=variable):
        create_chat_model(agent_config())


def test_unknown_provider_is_a_clear_error(env):
    env.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(LLMConfigurationError, match="wandb, openai, anthropic, bedrock"):
        create_chat_model(agent_config())


def test_provider_name_is_case_insensitive(env):
    env.setenv("LLM_PROVIDER", " WandB ")
    assert llm_module.llm_provider() == "wandb"


def test_no_agent_builds_a_model_itself():
    # Every agent goes through the factory, so switching providers is a setting
    for agent_file in sorted(AGENTS_DIR.glob("*/src/agent.py")):
        text = agent_file.read_text()
        assert "create_chat_model(config)" in text, agent_file
        for client in ("ChatBedrockConverse(", "ChatOpenAI(", "ChatAnthropic("):
            assert client not in text, f"{agent_file} builds {client}"


def test_reasoning_text_is_kept(env):
    # gpt-oss on W&B Inference returns its reasoning in a field ChatOpenAI drops
    env.setenv("WANDB_API_KEY", "wb-key")
    llm = create_chat_model(agent_config())
    response = {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "Four", "reasoning": "2 + 2 is 4."}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    message = llm._create_chat_result(response).generations[0].message
    assert message.content == "Four"
    assert message.additional_kwargs["reasoning_content"] == "2 + 2 is 4."


def test_no_reasoning_field_adds_nothing(env):
    env.setenv("WANDB_API_KEY", "wb-key")
    llm = create_chat_model(agent_config())
    response = {
        "id": "chatcmpl-2", "object": "chat.completion", "created": 0, "model": "gpt-4.1-mini",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hi"}}],
    }
    assert "reasoning_content" not in llm._create_chat_result(response).generations[0].message.additional_kwargs


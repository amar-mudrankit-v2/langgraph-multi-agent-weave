"""
Chat model factory: the one place that knows which LLM provider is used.
Every agent imports create_chat_model from here.

Every agent asks for "a chat model" and gets a LangChain BaseChatModel, so
tool calling, structured output and tracing work the same on every provider.
LLM_PROVIDER picks the provider:

| LLM_PROVIDER    | Talks to                                             | Key               | Default LLM_MODEL   |
| --------------- | ---------------------------------------------------- | ----------------- | ------------------- |
| wandb (default) | W&B Inference = CoreWeave Serverless Inference       | WANDB_API_KEY     | openai/gpt-oss-120b |
| openai          | OpenAI, or any OpenAI-compatible server via          | OPENAI_API_KEY    | gpt-4.1-mini        |
|                 | LLM_BASE_URL (vLLM, Ollama, OpenRouter, ...)         |                   |                     |
| anthropic       | Anthropic                                            | ANTHROPIC_API_KEY | claude-haiku-5-5    |
| bedrock         | Amazon Bedrock (the original sample's behaviour)     | AWS credentials   | the agent's         |
|                 |                                                      |                   | BEDROCK_MODEL_ID    |

Other settings, all optional:
  LLM_MODEL       model name for the chosen provider
  LLM_API_KEY     key to use instead of the provider's own variable above
  LLM_BASE_URL    endpoint override (wandb, openai)
  WANDB_PROJECT   "team/project" that W&B Inference usage is billed to
  LLM_TIMEOUT     seconds per request (default 60)
  LLM_MAX_RETRIES retries on rate limits and server errors (default 2)

Each agent keeps its own temperature and token limit in its config
(LLM_TEMPERATURE, LLM_MAX_TOKENS).
"""

import logging
import os
from functools import lru_cache
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)

WANDB_INFERENCE_URL = "https://api.inference.wandb.ai/v1"

DEFAULT_MODELS = {
    "wandb": "openai/gpt-oss-120b",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-5-5",
}

PROVIDERS = ("wandb", "openai", "anthropic", "bedrock")


class LLMConfigurationError(ValueError):
    """Raised when the LLM settings are missing or invalid."""


def llm_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "wandb").strip().lower()
    if provider not in PROVIDERS:
        raise LLMConfigurationError(f"LLM_PROVIDER={provider!r} is not one of {', '.join(PROVIDERS)}")
    return provider


def _api_key(provider_variable: str, provider: str) -> str:
    key = os.getenv("LLM_API_KEY") or os.getenv(provider_variable)
    if not key:
        raise LLMConfigurationError(f"LLM_PROVIDER={provider} needs {provider_variable} (or LLM_API_KEY)")
    return key


def _field(obj: Any, name: str) -> Any:
    """A field of a dict or an OpenAI response object, extra fields included."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    value = getattr(obj, name, None)
    if value is None:
        value = (getattr(obj, "model_extra", None) or {}).get(name)
    return value


@lru_cache(maxsize=1)
def _chat_openai_with_reasoning() -> type:
    """
    ChatOpenAI that keeps the model's reasoning text.

    Reasoning models served through OpenAI-compatible APIs (gpt-oss on W&B
    Inference, vLLM, OpenRouter) return their reasoning in a non-standard
    `reasoning` or `reasoning_content` field, which ChatOpenAI drops. This
    copies it to the message's additional_kwargs["reasoning_content"], where
    the Weave tracer records it. Streaming chunks are not covered.
    """
    from langchain_core.messages import AIMessage
    from langchain_openai import ChatOpenAI

    class ChatOpenAIWithReasoning(ChatOpenAI):
        def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> Any:
            result = super()._create_chat_result(response, generation_info)
            for generation, choice in zip(result.generations, _field(response, "choices") or []):
                message = _field(choice, "message")
                reasoning = _field(message, "reasoning") or _field(message, "reasoning_content")
                if isinstance(reasoning, str) and reasoning and isinstance(generation.message, AIMessage):
                    generation.message.additional_kwargs["reasoning_content"] = reasoning
            return result

    return ChatOpenAIWithReasoning


def create_chat_model(config) -> BaseChatModel:
    """
    Build the chat model for the configured provider.

    `config` is the agent's config object; it supplies llm_temperature and
    llm_max_tokens, and for Bedrock its original settings (bedrock_model_id,
    aws_default_region, aws_credentials_profile).
    """
    provider = llm_provider()
    common = {
        "temperature": config.llm_temperature,
        "max_tokens": config.llm_max_tokens,
        "timeout": float(os.getenv("LLM_TIMEOUT", "60")),
        "max_retries": int(os.getenv("LLM_MAX_RETRIES", "2")),
    }

    if provider in ("wandb", "openai"):
        model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
        kwargs = dict(common, model=model)
        if provider == "wandb":
            kwargs["base_url"] = os.getenv("LLM_BASE_URL") or WANDB_INFERENCE_URL
            kwargs["api_key"] = _api_key("WANDB_API_KEY", provider)
            if os.getenv("WANDB_PROJECT"):
                # W&B Inference reads the OpenAI project header as "team/project"
                kwargs["default_headers"] = {"OpenAI-Project": os.environ["WANDB_PROJECT"]}
        else:
            kwargs["api_key"] = _api_key("OPENAI_API_KEY", provider)
            if os.getenv("LLM_BASE_URL"):
                kwargs["base_url"] = os.environ["LLM_BASE_URL"]
        llm = _chat_openai_with_reasoning()(**kwargs)

    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        model = os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
        common["default_request_timeout"] = common.pop("timeout")
        llm = ChatAnthropic(model=model, api_key=_api_key("ANTHROPIC_API_KEY", provider), **common)

    else:  # bedrock
        from langchain_aws import ChatBedrockConverse

        model = os.getenv("LLM_MODEL") or config.bedrock_model_id
        kwargs = {
            "model_id": model,
            "temperature": config.llm_temperature,
            "max_tokens": config.llm_max_tokens,
            "region_name": config.aws_default_region,
        }
        # Local development uses a named AWS profile; on AWS (Lambda/ECS) the
        # default credential chain applies. Same rule as the original sample.
        if not os.getenv("AWS_EXECUTION_ENV") and config.aws_credentials_profile:
            kwargs["credentials_profile_name"] = config.aws_credentials_profile
        llm = ChatBedrockConverse(**kwargs)

    logger.info(f"Chat model: provider={provider}, model={model}")
    return llm

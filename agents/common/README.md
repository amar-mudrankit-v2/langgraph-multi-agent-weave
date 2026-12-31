# agent-common

Code shared by every agent. Install this folder together with the agents,
for example `pip install -e agents/common -e agents/order-management-agent`;
the Dockerfiles and CI do the same. Editable installs pick up changes here
without reinstalling.

The agents' `pyproject.toml` files don't list it as a dependency on purpose:
a package named `agent-common` exists on PyPI, and pip would install that one
for an agent installed on its own.

| Module | Provides |
| --- | --- |
| `agent_common.llm` | `create_chat_model(config)`: the chat model for the provider in `LLM_PROVIDER` (W&B Inference by default) |
| `agent_common.knowledge_base` | BM25 search over the text files in `agents/knowledge-base` (`KNOWLEDGE_BASE_DIR` to use another folder) |
| `agent_common.tracing` | Weave tracing: a turn per request, a span per sub-agent call carried over HTTP (`traceparent`), and a LangChain callback that records model and tool calls |
| `agent_common.memory` | `PostgresCheckpointer(schema=...)`: each agent's conversation memory, in its own schema of the one PostgreSQL |

Tests: `cd agents/common && pip install -e ".[test]" && python -m pytest`

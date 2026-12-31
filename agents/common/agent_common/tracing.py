"""
Weave tracing: one customer turn becomes one trace in Weave's Agents view,
although it runs in several services.

How the pieces fit:

- The supervisor opens a Turn for each request and a SubAgent span around each
  HTTP call to a sub-agent (`turn`, `subagent`).
- The trace travels with that call: `outgoing_headers` adds the W3C
  `traceparent` header and the conversation id.
- Each sub-agent picks the trace up again (`continue_trace`), so its model and
  tool spans nest under the supervisor's SubAgent span.
- `WeaveTracer`, a LangChain callback handler passed in each graph's config,
  turns every chat-model call and tool call into a Weave span, with token
  usage.

The Conversation SDK sends spans over OpenTelemetry, and each service exports
its own spans; Weave joins them into one trace by trace and parent ids.

Tracing is off unless WANDB_PROJECT (`entity/project`) is set: every function
here then does nothing, and the agents run exactly as before. TRACE_SPANS_FILE
writes the spans to a local file instead of Weave, for debugging offline.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from typing import Any, AsyncIterator, Callable, Iterator, Mapping, Optional
from uuid import UUID

# Weave reports its own errors to Sentry, from import on, unless told not to
os.environ.setdefault("WANDB_ERROR_REPORTING", "false")

from langchain_core.callbacks import BaseCallbackHandler  # noqa: E402
from langchain_core.messages import BaseMessage  # noqa: E402
from opentelemetry import context as otel_context  # noqa: E402
from opentelemetry import propagate  # noqa: E402
from weave.conversation import (  # noqa: E402
    LLM,
    Conversation,
    Message,
    SubAgent,
    TextPart,
    Tool,
    ToolCallPart,
    ToolCallResponsePart,
    Turn,
    Usage,
    get_current_conversation,
    get_current_turn,
)

logger = logging.getLogger(__name__)

CONVERSATION_HEADER = "x-conversation-id"
INIT_ATTEMPTS = 3
INIT_RETRY_SECONDS = 2.0

_enabled = False


def weave_project() -> Optional[str]:
    """The W&B `entity/project` traces go to; the same setting bills W&B Inference."""
    return (os.getenv("WANDB_PROJECT") or "").strip() or None


def agent_version() -> str:
    """
    The version of the agent system, stamped on every span (AGENT_VERSION,
    default v1). Weave's Agents view lists versions per agent, so v1, v2 and
    v3 of the same agents can be compared side by side.
    """
    return (os.getenv("AGENT_VERSION") or "").strip() or "v1"


def _stamp(span: Any, **attributes: Any) -> None:
    """Set attributes on a Weave span's OpenTelemetry span, if it has one."""
    otel_span = getattr(span, "_otel_span", None)
    if otel_span is None:
        return
    for key, value in attributes.items():
        if value is not None and value != "":
            otel_span.set_attribute(key, value)


def init_tracing(service: str) -> bool:
    """Start Weave for this service if a project is configured. Returns whether tracing is on."""
    global _enabled
    spans_file = (os.getenv("TRACE_SPANS_FILE") or "").strip()
    if spans_file:
        _write_spans_to(spans_file)
        _enabled = True
        logger.info("Tracing %s to %s instead of Weave", service, spans_file)
        return True
    project = weave_project()
    if not project:
        logger.info("Weave tracing off for %s: set WANDB_PROJECT=<entity>/<project> to turn it on", service)
        return False
    import weave

    # Tracing must never stop an agent from starting. Retries cover services
    # starting together: they all try to create a new project at once, and
    # W&B rejects all but one with a duplicate-name error.
    for attempt in range(1, INIT_ATTEMPTS + 1):
        try:
            # Our spans come from WeaveTracer; Weave's automatic LangChain and
            # OpenAI patches would record every call a second time
            weave.init(project, settings={"implicitly_patch_integrations": False})
        except Exception as error:
            if attempt == INIT_ATTEMPTS:
                logger.error("Weave tracing OFF for %s: could not start Weave for %s: %s", service, project, error)
                return False
            logger.warning("Starting Weave for %s failed (attempt %d), retrying: %s", service, attempt, error)
            time.sleep(INIT_RETRY_SECONDS * attempt)
            continue
        _enabled = True
        logger.info("Weave tracing on for %s, project %s", service, project)
        return True
    return False


def _write_spans_to(path: str) -> None:
    """
    Offline debugging: append finished spans to a file, one JSON object per
    line, instead of sending them to Weave. Each service can write its own
    file; a trace across services is then checked by trace and parent ids.
    """
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

    out = open(path, "a", encoding="utf-8")
    exporter = ConsoleSpanExporter(out=out, formatter=lambda span: span.to_json(indent=None) + "\n")
    provider = TracerProvider(resource=Resource.create({"service.name": "agents"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)


def fastapi_options() -> dict[str, Any]:
    """
    Settings for FastAPI(...): turn off FastAPI's own OpenTelemetry spans.
    FastAPI 0.170+ records every request once a tracer is installed, which
    would put HTTP spans, and a second trace per request, into the Agents view.
    Older FastAPI has no such spans and no such setting.
    """
    import inspect

    from fastapi import FastAPI

    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        return {"telemetry": {"tracing": False}}
    return {}


def tracing_enabled() -> bool:
    return _enabled


# --- the supervisor's side ----------------------------------------------------------

@contextmanager
def turn(conversation_id: str, user_message: str, agent_name: str, model: str = "") -> Iterator[Turn]:
    """
    One customer turn: the root of its trace.

    Each request makes its own Conversation object; they all carry the same
    id (the session id), which is what Weave groups the turns by. A shared
    object would not help: it keeps per-turn state, and start_turn() ends
    the previous turn, so two requests in one session at once would close
    each other's turns.
    """
    with Conversation(conversation_id=conversation_id, agent_name=agent_name, model=model) as conversation:
        with conversation.start_turn(user_message=user_message) as current:
            _stamp(current, **{"gen_ai.agent.version": agent_version()})
            yield current


@contextmanager
def subagent(name: str, message: str = "") -> Iterator[Optional[SubAgent]]:
    """A span around one call to a sub-agent, inside the current turn (none outside a turn)."""
    current = get_current_turn()
    if current is None:
        yield None
        return
    span = current.start_subagent(name=name)
    if message:
        span.input_messages = [Message(role="user", content=message)]
    with span:
        _stamp(span, **{"gen_ai.agent.version": agent_version()})
        yield span


async def turn_stream(
    updates: AsyncIterator[Any],
    conversation_id: str,
    user_message: str,
    agent_name: str,
    answer_of: Callable[[Any], Optional[str]],
    error_of: Callable[[Any], Optional[str]],
) -> AsyncIterator[Any]:
    """
    A streamed turn: pass each update through, inside one turn. answer_of
    and error_of pick the final answer, or an error, out of an update; the
    last answer is recorded on the turn, and an error marks it as failed.
    """
    with turn(conversation_id, user_message, agent_name=agent_name) as current:
        answer = None
        async for update in updates:
            answer = answer_of(update) or answer
            error = error_of(update)
            if error:
                current.record_error(RuntimeError(error))
            yield update
        if answer:
            current.record(output_messages=[assistant(answer)])


def annotate_turn(**attributes: Any) -> None:
    """
    Add searchable attributes to the current turn's span, such as the routing
    decision. Weave stores them as custom attributes, which the Spans and
    Conversations views can filter on. Lists become comma-separated text;
    None values are skipped. Does nothing outside a turn.
    """
    current = get_current_turn()
    if current is None:
        return
    _stamp(current, **{key: ",".join(map(str, value)) if isinstance(value, (list, tuple)) else value
                       for key, value in attributes.items()})


def record_turn_error(error: BaseException) -> None:
    """Mark the current turn as failed (it may still return an answer)."""
    current = get_current_turn()
    if current is not None:
        current.record_error(error)


def assistant(text: str) -> Message:
    """An answer, for a turn's or sub-agent's output_messages."""
    return Message(role="assistant", content=text)


def outgoing_headers(conversation_id: str) -> dict[str, str]:
    """Headers that carry the current trace to another service."""
    headers: dict[str, str] = {}
    propagate.inject(headers)
    if conversation_id:
        headers[CONVERSATION_HEADER] = conversation_id
    return headers


# --- a sub-agent's side ---------------------------------------------------------------

@contextmanager
def continue_trace(headers: Mapping[str, str], agent_name: str, conversation_id: str = "") -> Iterator[Conversation]:
    """
    Continue the caller's trace in this service: spans opened inside nest
    under the span that sent `headers`. Without trace headers (a direct call)
    the spans start a trace of their own.
    """
    carrier = {key.lower(): value for key, value in headers.items()}
    token = otel_context.attach(propagate.extract(carrier))
    try:
        conversation_id = carrier.get(CONVERSATION_HEADER) or conversation_id
        with Conversation(conversation_id=conversation_id, agent_name=agent_name) as conversation:
            yield conversation
    finally:
        otel_context.detach(token)


# --- model and tool calls ---------------------------------------------------------------

def _start(span: LLM | Tool, name: str) -> None:
    """
    Start a span under the current OTel context without making it current.

    LangChain reports a call's start and end in separate callbacks, which can
    run in different contexts, so the span must not sit on the context stack.
    SubAgent.start takes set_current=False for this; LLM and Tool don't yet, so
    this uses the same internal step (see the README's notes on Weave).
    """
    span._parent_otel_context = otel_context.get_current()
    span._start_otel_span(name, set_current=False)
    # Name the agent that made the call. Without it Weave credits every
    # model and tool call in the trace to the root agent, the supervisor,
    # even those made inside a sub-agent's own service.
    conversation = get_current_conversation()
    _stamp(span, **{
        "gen_ai.agent.name": conversation.agent_name if conversation is not None else None,
        "gen_ai.agent.version": agent_version(),
    })


def _to_weave_message(message: BaseMessage) -> Message:
    role = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}.get(message.type, message.type)
    text = message.content if isinstance(message.content, str) else json.dumps(message.content, default=str)
    if message.type == "tool":
        # A tool's reply, linked by id to the model's request for it
        return Message(role=role, parts=[ToolCallResponsePart(id=getattr(message, "tool_call_id", "") or "", response=text)])
    calls = getattr(message, "tool_calls", None) or []
    if not calls:
        return Message(role=role, content=text)
    parts: list[Any] = [TextPart(content=text)] if text else []
    parts += [ToolCallPart(id=c.get("id") or "", name=c["name"], arguments=json.dumps(c.get("args", {}), default=str)) for c in calls]
    return Message(role=role, parts=parts)


def _usage(message: Any) -> Usage:
    meta = getattr(message, "usage_metadata", None) or {}
    details = meta.get("output_token_details") or {}
    cached = (meta.get("input_token_details") or {}).get("cache_read") or 0
    return Usage(
        input_tokens=meta.get("input_tokens") or 0,
        output_tokens=meta.get("output_tokens") or 0,
        total_tokens=meta.get("total_tokens"),
        reasoning_tokens=details.get("reasoning") or 0,
        cache_read_input_tokens=cached,
    )


class WeaveTracer(BaseCallbackHandler):
    """Records every chat-model call and tool call of a LangChain run as a Weave span."""

    # Run in the caller's thread, in order: a call's end is never handled before its start
    run_inline = True

    def __init__(self, provider_name: str = "") -> None:
        self.provider_name = provider_name
        self._llms: dict[UUID, LLM] = {}
        self._tools: dict[UUID, Tool] = {}

    def on_chat_model_start(self, serialized: dict, messages: list[list[BaseMessage]], *, run_id: UUID, **kwargs: Any) -> None:
        params = kwargs.get("invocation_params") or {}
        metadata = kwargs.get("metadata") or {}
        model = params.get("model") or params.get("model_name") or metadata.get("ls_model_name") or ""
        llm = LLM(
            model=model,
            provider_name=self.provider_name or metadata.get("ls_provider", ""),
            input_messages=[_to_weave_message(m) for m in (messages[0] if messages else [])],
            request_temperature=params.get("temperature"),
            request_max_tokens=params.get("max_tokens") or params.get("max_completion_tokens"),
        )
        _start(llm, f"chat {model}".strip())
        self._llms[run_id] = llm

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        llm = self._llms.pop(run_id, None)
        if llm is None:
            return
        generation = response.generations[0][0] if response.generations and response.generations[0] else None
        message = getattr(generation, "message", None)
        if message is not None:
            meta = getattr(message, "response_metadata", None) or {}
            finish = meta.get("finish_reason")
            reasoning = (getattr(message, "additional_kwargs", None) or {}).get("reasoning_content")
            llm.record(
                reasoning=reasoning if isinstance(reasoning, str) and reasoning else None,
                output_messages=[_to_weave_message(message)],
                usage=_usage(message),
                response_id=meta.get("id") or getattr(message, "id", None) or "",
                response_model=meta.get("model_name") or llm.model,
                finish_reasons=[finish] if finish else [],
            )
        llm.end()

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        llm = self._llms.pop(run_id, None)
        if llm is not None:
            llm.record_error(error)
            llm.end()

    def on_tool_start(self, serialized: dict, input_str: str, *, run_id: UUID, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        inputs = kwargs.get("inputs")
        tool = Tool(
            name=name,
            arguments=inputs if inputs is not None else input_str,
            tool_call_id=(kwargs.get("metadata") or {}).get("tool_call_id", "") or "",
            tool_description=(serialized or {}).get("description", "") or "",
        )
        _start(tool, f"execute_tool {name}")
        self._tools[run_id] = tool

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        tool = self._tools.pop(run_id, None)
        if tool is None:
            return
        content = getattr(output, "content", output)
        tool.result = content if isinstance(content, (str, dict, list)) else str(content)
        tool.end()

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        tool = self._tools.pop(run_id, None)
        if tool is not None:
            tool.record_error(error)
            tool.end()


_tracer: Optional[WeaveTracer] = None


def callbacks() -> list[BaseCallbackHandler]:
    """Callbacks for a graph's config: the Weave tracer when tracing is on, else none."""
    global _tracer
    if not _enabled:
        return []
    if _tracer is None:
        _tracer = WeaveTracer(provider_name=os.getenv("LLM_PROVIDER", "wandb").strip().lower())
    return [_tracer]

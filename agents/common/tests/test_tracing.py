"""
Tests: one customer turn forms one trace across services.

Spans go to an in-memory exporter instead of W&B. The sub-agent's half of each
test runs in a fresh, empty context, as it would in another process, so the
only link between the two halves is the HTTP headers.
"""

import contextvars
import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_common import tracing

_exporter = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(_exporter))
trace.set_tracer_provider(_provider)


@pytest.fixture
def spans(monkeypatch):
    if trace.get_tracer_provider() is not _provider:
        pytest.skip("another OpenTelemetry provider is installed in this process")
    monkeypatch.setattr(tracing, "_enabled", True)
    monkeypatch.setattr(tracing, "_tracer", None)
    _exporter.clear()
    yield lambda: {s.name: s for s in _exporter.get_finished_spans()}
    _exporter.clear()


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"{order_id}: shipped"


@tool
def broken_tool(order_id: str) -> str:
    """Always fails."""
    raise RuntimeError("database down")


def fake_model(*messages):
    return GenericFakeChatModel(messages=iter(messages))


def answer(text, input_tokens=120, output_tokens=40, reasoning=25):
    return AIMessage(
        content=text,
        usage_metadata={
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "output_token_details": {"reasoning": reasoning},
        },
        response_metadata={"model_name": "openai/gpt-oss-120b", "finish_reason": "stop"},
    )


def in_another_process(fn):
    """Run fn with an empty context: no trace or conversation leaks in except through arguments."""
    return contextvars.Context().run(fn)


def test_subagent_calls_nest_under_the_supervisors_span(spans):
    with tracing.turn("sess-1", "Where is order ORD-1?", agent_name="supervisor"):
        with tracing.subagent("order_management", message="Where is order ORD-1?") as sub:
            headers = tracing.outgoing_headers("sess-1")

            def order_agent():
                with tracing.continue_trace(headers, agent_name="order_management"):
                    config = {"callbacks": tracing.callbacks()}
                    fake_model(answer("Shipped.")).invoke("Where is order ORD-1?", config=config)
                    lookup_order.invoke({"order_id": "ORD-1"}, config=config)

            in_another_process(order_agent)
            sub.record(output_messages=[tracing.assistant("ORD-1 has shipped.")])

    by_name = spans()
    turn_span = by_name["invoke_agent supervisor"]
    sub_span = by_name["invoke_agent order_management"]
    chat_span = next(s for n, s in by_name.items() if n.startswith("chat"))
    tool_span = by_name["execute_tool lookup_order"]

    # One trace, rooted at the customer's turn
    assert {s.context.trace_id for s in by_name.values()} == {turn_span.context.trace_id}
    assert turn_span.parent is None
    assert sub_span.parent.span_id == turn_span.context.span_id
    # The sub-agent's own calls hang under the supervisor's span for it
    assert chat_span.parent.span_id == sub_span.context.span_id
    assert tool_span.parent.span_id == sub_span.context.span_id
    # Same conversation on both sides
    assert chat_span.attributes["gen_ai.conversation.id"] == "sess-1"
    assert tool_span.attributes["gen_ai.conversation.id"] == "sess-1"
    # Calls made in the sub-agent's service are credited to that agent
    assert chat_span.attributes["gen_ai.agent.name"] == "order_management"
    assert tool_span.attributes["gen_ai.agent.name"] == "order_management"
    # Every span carries the system's version, so versions can be compared
    assert {s.attributes["gen_ai.agent.version"] for s in by_name.values()} == {"v1"}
    assert "ORD-1 has shipped." in sub_span.attributes["gen_ai.output.messages"]
    assert headers["traceparent"].split("-")[1] == format(turn_span.context.trace_id, "032x")


def test_agent_version_comes_from_the_environment(spans, monkeypatch):
    monkeypatch.setenv("AGENT_VERSION", "v2")
    with tracing.turn("sess-11", "Hi", agent_name="supervisor"):
        with tracing.subagent("order_management", message="Hi"):
            fake_model(answer("Hello.")).invoke("Hi", config={"callbacks": tracing.callbacks()})
    assert {s.attributes["gen_ai.agent.version"] for s in spans().values()} == {"v2"}


def test_supervisor_model_call_is_credited_to_the_supervisor(spans):
    with tracing.turn("sess-10", "Hi", agent_name="supervisor"):
        fake_model(answer("Hello.")).invoke("Hi", config={"callbacks": tracing.callbacks()})
    chat_span = next(s for n, s in spans().items() if n.startswith("chat"))
    assert chat_span.attributes["gen_ai.agent.name"] == "supervisor"


def test_model_call_records_usage_and_messages(spans):
    in_another_process(lambda: _run_model_alone())
    chat_span = next(s for n, s in spans().items() if n.startswith("chat"))
    attrs = chat_span.attributes

    assert attrs["gen_ai.usage.input_tokens"] == 120
    assert attrs["gen_ai.usage.output_tokens"] == 40
    assert attrs["gen_ai.response.model"] == "openai/gpt-oss-120b"
    assert "Where is order ORD-1?" in attrs["gen_ai.input.messages"]
    assert "Shipped." in attrs["gen_ai.output.messages"]


def _run_model_alone():
    with tracing.continue_trace({}, agent_name="order_management", conversation_id="sess-2"):
        fake_model(answer("Shipped.")).invoke("Where is order ORD-1?", config={"callbacks": tracing.callbacks()})


def test_direct_call_without_headers_starts_its_own_trace(spans):
    in_another_process(_run_model_alone)
    chat_span = next(s for n, s in spans().items() if n.startswith("chat"))
    assert chat_span.parent is None
    assert chat_span.attributes["gen_ai.conversation.id"] == "sess-2"


async def test_graph_config_reaches_calls_inside_nodes(spans):
    # The agents pass the tracer once, in the graph's config; LangChain must
    # hand it to the model and tool calls made inside the nodes
    model = fake_model(
        AIMessage(content="", tool_calls=[{"name": "lookup_order", "args": {"order_id": "ORD-7"}, "id": "c1"}]),
        answer("ORD-7 has shipped."),
    )

    async def agent_node(state):
        return {"messages": [await model.ainvoke(state["messages"])]}

    def route(state):
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode([lookup_order]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route)
    graph.add_edge("tools", "agent")
    app = graph.compile()

    with tracing.continue_trace({}, agent_name="order_management", conversation_id="sess-3"):
        await app.ainvoke({"messages": [("user", "Where is ORD-7?")]}, config={"callbacks": tracing.callbacks()})

    finished = _exporter.get_finished_spans()
    names = [s.name for s in finished]
    assert names.count("execute_tool lookup_order") == 1
    assert sum(n.startswith("chat") for n in names) == 2
    tool_span = next(s for s in finished if s.name == "execute_tool lookup_order")
    assert "ORD-7: shipped" in tool_span.attributes["gen_ai.tool.call.result"]
    # The model's request to call the tool is on the first chat span
    first_chat = min((s for s in finished if s.name.startswith("chat")), key=lambda s: s.start_time)
    assert "lookup_order" in first_chat.attributes["gen_ai.output.messages"]


def test_graph_config_reaches_calls_in_sync_nodes(spans):
    # The order agent's model node is a plain function that calls invoke()
    model = fake_model(answer("Shipped."))

    def agent_node(state):
        return {"messages": [model.invoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)

    def run():
        with tracing.continue_trace({}, agent_name="order_management", conversation_id="sess-6"):
            graph.compile().invoke({"messages": [("user", "Where is ORD-8?")]}, config={"callbacks": tracing.callbacks()})

    in_another_process(run)
    chat_span = next(s for n, s in spans().items() if n.startswith("chat"))
    assert chat_span.attributes["gen_ai.conversation.id"] == "sess-6"


def test_failed_tool_is_marked_as_an_error(spans):
    def run():
        with tracing.continue_trace({}, agent_name="order_management", conversation_id="sess-4"):
            with pytest.raises(RuntimeError):
                broken_tool.invoke({"order_id": "ORD-1"}, config={"callbacks": tracing.callbacks()})

    in_another_process(run)
    tool_span = spans()["execute_tool broken_tool"]
    assert tool_span.status.status_code == trace.StatusCode.ERROR


def test_tracing_is_off_without_a_project(monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.setattr(tracing, "_enabled", False)

    assert tracing.init_tracing("order_management") is False
    assert tracing.callbacks() == []
    # No active span: only the conversation id travels
    assert in_another_process(lambda: tracing.outgoing_headers("sess-5")) == {"x-conversation-id": "sess-5"}


def fake_weave_init(monkeypatch, failures):
    """Replace weave.init with one that fails `failures` times, then succeeds."""
    import weave

    calls = []

    def init(project, settings=None):
        calls.append(project)
        if len(calls) <= failures:
            raise RuntimeError("Duplicate entry for project")

    monkeypatch.setattr(weave, "init", init)
    monkeypatch.setattr(tracing, "INIT_RETRY_SECONDS", 0)
    monkeypatch.setattr(tracing, "_enabled", False)
    monkeypatch.setenv("WANDB_PROJECT", "team/demo")
    monkeypatch.delenv("TRACE_SPANS_FILE", raising=False)
    return calls


def test_weave_start_is_retried(monkeypatch):
    # Services starting together race to create a new project
    calls = fake_weave_init(monkeypatch, failures=2)
    assert tracing.init_tracing("order_management") is True
    assert len(calls) == 3
    assert tracing.tracing_enabled()


def test_weave_failing_to_start_does_not_stop_the_agent(monkeypatch):
    calls = fake_weave_init(monkeypatch, failures=99)
    assert tracing.init_tracing("order_management") is False  # no exception
    assert len(calls) == tracing.INIT_ATTEMPTS
    assert tracing.callbacks() == []


def test_failed_turn_is_marked_as_an_error(spans):
    with tracing.turn("sess-7", "Help", agent_name="supervisor"):
        tracing.record_turn_error(RuntimeError("graph crashed"))
    assert spans()["invoke_agent supervisor"].status.status_code == trace.StatusCode.ERROR


def test_tool_reply_is_linked_to_the_models_request():
    from langchain_core.messages import AIMessage, ToolMessage

    request = tracing._to_weave_message(AIMessage(content="", tool_calls=[{"id": "call-1", "name": "check_shipping_status", "args": {"order_id": "ORD-1"}}]))
    reply = tracing._to_weave_message(ToolMessage(content="Shipped", tool_call_id="call-1"))
    assert request.parts[0].type == "tool_call" and request.parts[0].id == "call-1"
    assert reply.role == "tool"
    assert reply.parts[0].type == "tool_call_response"
    assert reply.parts[0].id == "call-1" and reply.parts[0].response == "Shipped"


async def test_streamed_turn_records_the_answer(spans):
    async def updates():
        yield {"type": "progress", "answer": None}
        yield {"type": "progress", "answer": "ORD-1 has shipped."}
        yield {"type": "done", "answer": None}

    seen = [u async for u in tracing.turn_stream(
        updates(), conversation_id="sess-8", user_message="Where is ORD-1?", agent_name="supervisor",
        answer_of=lambda u: u["answer"], error_of=lambda u: None)]
    assert len(seen) == 3  # every update passes through
    turn_span = spans()["invoke_agent supervisor"]
    assert turn_span.attributes["gen_ai.conversation.id"] == "sess-8"
    assert "ORD-1 has shipped." in turn_span.attributes["gen_ai.output.messages"]
    assert turn_span.status.status_code != trace.StatusCode.ERROR


async def test_streamed_turn_with_an_error_update_is_marked_failed(spans):
    async def updates():
        yield {"type": "error", "error": "graph crashed"}

    [u async for u in tracing.turn_stream(
        updates(), conversation_id="sess-9", user_message="Help", agent_name="supervisor",
        answer_of=lambda u: None, error_of=lambda u: u.get("error"))]
    assert spans()["invoke_agent supervisor"].status.status_code == trace.StatusCode.ERROR


def test_turn_annotations_are_stored_on_the_turn_span(spans):
    with tracing.turn("sess-12", "Where is ORD-1?", agent_name="supervisor"):
        tracing.annotate_turn(**{
            "routing.selected_agents": ["order_management", "product_recommendation"],
            "routing.intent_confidence": 0.93,
            "routing.direct_response": False,
            "routing.unset": None,
        })
    attributes = spans()["invoke_agent supervisor"].attributes
    assert attributes["routing.selected_agents"] == "order_management,product_recommendation"
    assert attributes["routing.intent_confidence"] == 0.93
    assert attributes["routing.direct_response"] is False
    assert "routing.unset" not in attributes


def test_turn_annotations_outside_a_turn_do_nothing(spans):
    tracing.annotate_turn(**{"routing.selected_agents": ["order_management"]})
    assert spans() == {}


def test_model_reasoning_is_recorded(spans):
    message = AIMessage(content="Route to order_management.",
                        additional_kwargs={"reasoning_content": "The customer asks about an order."})
    with tracing.turn("sess-13", "Where is ORD-1?", agent_name="supervisor"):
        fake_model(message).invoke("Where is ORD-1?", config={"callbacks": tracing.callbacks()})
    chat_span = next(s for n, s in spans().items() if n.startswith("chat"))
    output = json.loads(chat_span.attributes["gen_ai.output.messages"])
    parts = [part for message in output for part in message.get("parts", [])]
    assert {"type": "reasoning", "content": "The customer asks about an order."} in parts


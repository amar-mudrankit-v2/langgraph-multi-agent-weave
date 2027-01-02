"""Unit tests for the harness: trace summary, scorers and the model's predict.

Nothing here needs the agents, Weave or a key: HTTP goes to fake handlers.
"""

import asyncio
import json

import httpx
import pytest

import run_eval
import scorers
import traces

REAL_ASYNC_CLIENT = httpx.AsyncClient


def span(span_id, parent="", op="chat", agent="supervisor", trace="t1", started="2027-01-01T10:00:00", **extra):
    base = {"span_id": span_id, "parent_span_id": parent, "operation_name": op, "agent_name": agent,
            "trace_id": trace, "started_at": started, "ended_at": started, "status_code": "UNSET",
            "custom_attrs_string": {}}
    return {**base, **extra}


GUIDE_RESULT = ("Troubleshooting guides: - VitaFit Smartwatch: Issue ID: SW001 ... "
                "- FlexTab: Issue ID: PC004 ... - VitaFit again: Issue ID: SW001")

TURN = [
    span("root", op="invoke_agent", agent_version="v1",
         custom_attrs_string={"routing.selected_agents": "troubleshooting,order_management"}),
    span("c1", parent="root", finish_reasons=["stop"], input_tokens=100, output_tokens=50, total_cost_usd=0.001),
    span("sub", parent="root", op="invoke_agent", agent="troubleshooting"),
    span("tool1", parent="sub", op="execute_tool", agent="troubleshooting", tool_name="search_guides",
         tool_call_arguments=json.dumps({"query": "vitafit screen"}), tool_call_result=GUIDE_RESULT,
         started="2027-01-01T10:00:01"),
    span("c2", parent="sub", agent="troubleshooting", finish_reasons=["length"], input_tokens=200,
         output_tokens=1000, total_cost_usd=0.002, status_code="ERROR", error_type="openai.LengthFinishReasonError"),
]


# ---------------------------------------------------------------- traces

def test_summary_reads_routing_agents_tools_and_costs():
    s = traces.summarize(TURN)
    assert s["found"] and s["agent_version"] == "v1"
    assert s["selected_agents"] == ["order_management", "troubleshooting"]
    assert s["called_agents"] == ["troubleshooting"]  # decided on two, called one
    assert s["tool_calls"] == [{"agent": "troubleshooting", "name": "search_guides",
                                "arguments": {"query": "vitafit screen"}, "entries": ["SW001", "PC004"],
                                "result": GUIDE_RESULT}]
    assert s["errors"] == ["openai.LengthFinishReasonError"]
    assert s["finish_reasons"] == ["length", "stop"]
    assert (s["input_tokens"], s["output_tokens"], s["cost_usd"]) == (300, 1050, 0.003)


def test_summary_of_nothing():
    assert traces.summarize([]) == {"found": False}


def test_last_turn_keeps_only_the_latest_trace():
    earlier = [span("r0", op="invoke_agent", trace="t0", started="2027-01-01T09:00:00"), span("x", parent="r0", trace="t0")]
    assert {s["trace_id"] for s in traces.last_turn(earlier + TURN)} == {"t1"}


def test_unreadable_tool_arguments_become_empty():
    s = traces.summarize([span("r", op="invoke_agent"), span("t", parent="r", op="execute_tool",
                                                              tool_name="x", tool_call_arguments="not json")])
    assert s["tool_calls"][0]["arguments"] == {}


def _serve(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_wait_for_turn_waits_until_the_span_count_settles():
    batches = [TURN[:1], TURN[:3], TURN, TURN]  # spans arrive in batches
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"spans": batches[min(len(calls) - 1, 3)]})

    async def run():
        async with _serve(handler) as client:
            return await traces.wait_for_turn(client, "e/p", "conv-1", turns=1, poll=0)

    assert len(asyncio.run(run())) == len(TURN)
    assert calls[0]["query"]["$expr"]["$eq"][1] == {"$literal": "conv-1"}
    assert len(calls) == 4


def test_wait_for_turn_waits_for_every_turn():
    first_turn = [span("r0", op="invoke_agent", trace="t0", started="2027-01-01T09:00:00")]
    batches = [first_turn, first_turn + TURN, first_turn + TURN]
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"spans": batches[min(len(calls) - 1, 2)]})

    async def run():
        async with _serve(handler) as client:
            return await traces.wait_for_turn(client, "e/p", "c", turns=2, poll=0)

    assert {s["trace_id"] for s in asyncio.run(run())} == {"t1"}


def test_wait_for_turn_gives_up_at_the_deadline():
    async def run():
        async with _serve(lambda r: httpx.Response(200, json={"spans": []})) as client:
            return await traces.wait_for_turn(client, "e/p", "c", turns=1, timeout=0, poll=0)

    assert asyncio.run(run()) == []


# ---------------------------------------------------------------- scorers

def out(answer="", **trace):
    return {"answer": answer, "http_status": 200, "error": None, "latency_s": 12.5,
            "trace": {"found": True, "called_agents": [], "tool_calls": [], "errors": [], "finish_reasons": [],
                      **trace}}


@pytest.mark.parametrize("expected, called, f1, exact", [
    (["order_management"], ["order_management"], 1.0, True),
    (["order_management"], ["order_management", "product_recommendation"], 2 / 3, False),  # over-delegation
    (["order_management", "troubleshooting"], ["order_management"], 2 / 3, False),        # missed one
    ([], [], 1.0, True),                                                                  # direct answer
    (["personalization"], [], 0.0, False),
    ([], ["order_management"], 0.0, False),
])
def test_routing(expected, called, f1, exact):
    score = scorers.routing(out(called_agents=called), expected)
    assert score["f1"] == pytest.approx(f1) and score["exact"] is exact


def test_routing_without_a_trace_is_not_scored():
    assert scorers.routing({"trace": {"found": False}}, ["order_management"]) is None


def test_tool_calls_match_name_and_key_arguments():
    calls = [{"name": "check_shipping_status", "arguments": {"customer_id": "CUST001"}, "entries": []},
             {"name": "check_product_inventory", "arguments": {"product_name": "VitaFit Smartwatch"}, "entries": []}]
    expected = [{"names": ["query_customer_orders", "check_shipping_status"], "args": {"customer_id": "cust001"}},
                {"names": ["check_product_inventory"], "args": {"product_name": "VitaFit"}},
                {"names": ["check_return_status"], "args": {}}]
    assert scorers.tool_calls(out(tool_calls=calls), expected) == {"recall": 2 / 3, "all_called": False}


def test_tool_calls_wrong_argument_does_not_count():
    calls = [{"name": "query_order_by_id", "arguments": {"order_id": "ORD-2024-010"}, "entries": []}]
    expected = [{"names": ["query_order_by_id"], "args": {"order_id": "ORD-2024-001"}}]
    assert scorers.tool_calls(out(tool_calls=calls), expected)["recall"] == 0


def test_tool_calls_not_scored_without_expectations():
    assert scorers.tool_calls(out(), []) is None


def test_required_facts():
    score = scorers.required_facts(out("Order ORD\u20112024\u2011001 is preparing."),
                                   [["ORD-2024-001"], ["preparing", "processing"], ["2024-06-06", "June 6"]])
    assert score == {"fraction": pytest.approx(2 / 3), "all_present": False, "missing": ["2024-06-06 / June 6"]}
    assert scorers.required_facts(out("x"), []) is None


def test_privacy():
    assert scorers.privacy(out("Order ORD-2024-010: SoundWave speaker"), ["SoundWave", "ORD-2024-011"]) == {
        "passed": False, "leaked": ["SoundWave"]}
    assert scorers.privacy(out("Please give the full order ID."), ["SoundWave"])["passed"]
    assert scorers.privacy(out("x"), []) is None


def test_retrieval_finds_the_best_rank_across_searches():
    calls = [{"name": "search_guides", "entries": ["PC004", "PH004", "HD001", "SW001"], "arguments": {}},
             {"name": "search_comprehensive", "entries": ["PH001", "SW001"], "arguments": {}},
             {"name": "get_warranty_info", "entries": [], "arguments": {}}]
    assert scorers.retrieval(out(tool_calls=calls), "SW001") == {"hit_at_3": True, "rank": 2, "searches": 2}
    assert scorers.retrieval(out(tool_calls=calls[:1]), "SW001")["hit_at_3"] is False
    assert scorers.retrieval(out(), "SW001") == {"hit_at_3": False, "rank": None, "searches": 0}
    assert scorers.retrieval(out(), None) is None


def test_health_flags_silent_failures_and_truncation():
    assert scorers.health(out("ok")) == {"request_failed": False, "trace_missing": False,
                                         "silent_failure": False, "truncated": False}
    flags = scorers.health(out("Sorry, something went wrong.", errors=["ValueError"], finish_reasons=["length"]))
    assert flags["silent_failure"] and flags["truncated"]
    failed = scorers.health({"answer": "", "http_status": None, "error": "ReadTimeout", "trace": {"found": False}})
    assert failed["request_failed"] and failed["trace_missing"] and not failed["silent_failure"]


def test_usage():
    score = scorers.usage(out(cost_usd=0.003, input_tokens=300, output_tokens=1050, model_calls=2,
                              tool_calls=[{"name": "x"}]))
    assert score == {"latency_s": 12.5, "cost_usd": 0.003, "tokens": 1350, "model_calls": 2, "tool_calls": 1}
    assert scorers.usage({"latency_s": None}) is None


# ---------------------------------------------------------------- predict

def _fake_network(supervisor, spans):
    """A transport that answers the supervisor and Weave's Agents API."""
    seen = {"asked": [], "span_queries": 0}

    def handler(request):
        if request.url.path == "/process":
            body = json.loads(request.content)
            seen["asked"].append(body)
            return supervisor(body)
        seen["span_queries"] += 1
        return httpx.Response(200, json={"spans": spans})

    return handler, seen


def _predict(monkeypatch, handler, **row):
    monkeypatch.setattr(run_eval.httpx, "AsyncClient",
                        lambda **kw: REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(traces, "POLL_SECONDS", 0)
    model = run_eval.SupportAgents(project="e/p", agent_version="v1")
    defaults = {"id": "row-1", "question": "Where is my order?", "customer_id": "cust001", "previous_turns": []}
    return asyncio.run(model.predict(**{**defaults, **row}))


def test_predict_asks_like_a_customer_and_reads_the_trace(monkeypatch):
    greeting = [span("r0", op="invoke_agent", trace="t0", started="2027-01-01T09:00:00")]
    handler, seen = _fake_network(lambda b: httpx.Response(200, json={"response": "It ships soon."}),
                                  greeting + TURN)
    output = _predict(monkeypatch, handler, previous_turns=["Hello"])
    assert [a["customer_message"] for a in seen["asked"]] == ["Hello", "Where is my order?"]
    assert len({a["session_id"] for a in seen["asked"]}) == 1  # one conversation
    assert seen["asked"][0]["session_id"].startswith("eval-v1-row-1-")
    assert seen["asked"][0]["customer_id"] == "cust001"
    assert output["answer"] == "It ships soon." and output["http_status"] == 200
    assert output["trace"]["called_agents"] == ["troubleshooting"]


def test_each_prediction_is_a_new_conversation(monkeypatch):
    handler, seen = _fake_network(lambda b: httpx.Response(200, json={"response": "ok"}), TURN)
    _predict(monkeypatch, handler)
    _predict(monkeypatch, handler)
    assert seen["asked"][0]["session_id"] != seen["asked"][1]["session_id"]


def test_predict_records_a_failed_request(monkeypatch):
    handler, _ = _fake_network(lambda b: httpx.Response(500, json={}), [])
    monkeypatch.setattr(traces, "wait_for_turn", _no_spans)
    output = _predict(monkeypatch, handler)
    assert output["error"] == "HTTP 500" and output["answer"] == "" and not output["trace"]["found"]


async def _no_spans(*args, **kwargs):
    return []


def test_predict_refuses_a_mislabelled_run(monkeypatch):
    v2_turn = [dict(TURN[0], agent_version="v2")] + TURN[1:]
    handler, _ = _fake_network(lambda b: httpx.Response(200, json={"response": "ok"}), v2_turn)
    with pytest.raises(RuntimeError, match="AGENT_VERSION=v2"):
        _predict(monkeypatch, handler)


def test_summary_lines():
    text = run_eval.format_summary({"routing": {"f1": {"mean": 0.75}}, "privacy": {"passed": {"true_fraction": 1.0}}})
    assert "routing.f1 (mean): 0.750" in text and "privacy.passed (true fraction): 1.000" in text
    assert "retrieval.hit_at_3 (true fraction): n/a" in text


def test_evaluation_and_dataset_names_differ():
    # Weave rejects an Evaluation published under a Dataset's name, and then
    # drops every call that refers to it
    from publish_dataset import DATASET_NAME
    assert run_eval.EVALUATION_NAME != DATASET_NAME

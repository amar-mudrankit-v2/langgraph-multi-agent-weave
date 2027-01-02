"""Unit tests: the faithfulness judge and its calibration, against a fake model server."""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

import calibration
import judge


# ---------------------------------------------------------------- kappa

def labels(faithful: int, unfaithful: int) -> list[bool]:
    return [True] * faithful + [False] * unfaithful


def test_kappa_matches_the_worked_example():
    # 40 answers: the human passes 30; the judge passes 28 of those and 4 of the 10 fails.
    # Agreement 0.85, chance 0.65, so kappa = 0.20 / 0.35
    human = labels(30, 10)
    judged = labels(28, 2) + labels(4, 6)
    assert calibration.cohen_kappa(human, judged) == pytest.approx(0.20 / 0.35)


def test_kappa_of_a_judge_that_always_passes_is_zero():
    # Right 75% of the time, and no better than chance
    assert calibration.cohen_kappa(labels(30, 10), labels(40, 0)) == pytest.approx(0.0)


def test_kappa_of_perfect_agreement_is_one():
    assert calibration.cohen_kappa(labels(30, 10), labels(30, 10)) == 1.0


def test_kappa_is_undefined_when_everyone_gives_one_label():
    assert calibration.cohen_kappa(labels(5, 0), labels(5, 0)) is None


def test_kappa_needs_paired_labels():
    with pytest.raises(ValueError):
        calibration.cohen_kappa([True], [True, False])


# ---------------------------------------------------------------- the judge

GUIDE = [{"agent": "troubleshooting", "name": "search_guides", "arguments": {"query": "vitafit screen"},
          "result": "VitaFit Smartwatch - Screen unresponsive (SW001): Perform a factory reset."}]


def fake_model(content: str, finish_reason: str = "stop", seen: list | None = None) -> AsyncOpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "created": 0, "model": judge.JUDGE_MODEL,
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        })
    return AsyncOpenAI(base_url=judge.INFERENCE_URL, api_key="test",
                       http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_judge_sends_the_rubric_evidence_and_answer():
    seen = []
    client = fake_model(json.dumps({"unsupported_claims": ["charge it for 30 minutes"], "verdict": "unfaithful"}),
                        seen=seen)
    verdict = asyncio.run(judge.judge(client, "My VitaFit screen froze", "Charge it for 30 minutes, then reset it.",
                                GUIDE, ["Hi"]))

    assert verdict == {"faithful": False, "unsupported_claims": ["charge it for 30 minutes"]}
    request = seen[0]
    prompt = request["messages"][0]["content"]
    for part in [judge.RUBRIC, "Perform a factory reset.", "Charge it for 30 minutes", "- Hi"]:
        assert part in prompt
    assert request["model"] == judge.JUDGE_MODEL
    assert request["response_format"]["json_schema"]["schema"] == judge.VERDICT_SCHEMA
    # Thinking off by default, deterministic
    assert request["chat_template_kwargs"] == {"thinking": False}
    assert request["temperature"] == 0.0


def test_thinking_judge_gets_room_and_its_recommended_temperature():
    seen = []
    client = fake_model(json.dumps({"unsupported_claims": [], "verdict": "faithful"}), seen=seen)
    assert (asyncio.run(judge.judge(client, "q", "a", GUIDE, thinking=True)))["faithful"] is True
    assert seen[0]["chat_template_kwargs"] == {"thinking": True}
    assert (seen[0]["temperature"], seen[0]["max_tokens"]) == (0.6, 32000)


def test_a_judge_cut_off_mid_verdict_is_an_error_not_a_verdict():
    client = fake_model("", finish_reason="length")
    with pytest.raises(RuntimeError, match="length"):
        asyncio.run(judge.judge(client, "q", "a", GUIDE))


def test_evidence_lists_each_call_with_its_whole_result():
    text = judge.evidence_text(GUIDE + [{"agent": "order_management", "name": "get_order_summary", "arguments": {},
                                         "result": ""}])
    assert "[troubleshooting] search_guides(query='vitafit screen') returned:\n" in text
    assert "Perform a factory reset." in text
    assert "[order_management] get_order_summary() returned:\n(nothing)" in text
    assert judge.evidence_text([]) == "(no tools were called)"


def test_the_scorer_skips_failed_requests():
    assert asyncio.run(judge.FaithfulnessJudge().score(output={"answer": ""}, question="q", previous_turns=[])) is None


# ---------------------------------------------------------------- calibration

def turn(version, row, category, n=0):
    return {"version": version, "row": row, "category": category, "conversation_id": f"{version}-{row}-{n}",
            "answer": "an answer"}


def test_pick_takes_one_answer_per_row_alternating_versions():
    turns = [turn(v, f"ts-{i}", "troubleshooting", n) for v in ["v1", "v1.1"] for i in range(5) for n in range(3)]
    turns += [turn("v1", "order-1", "order_status"), {**turn("v1.1", "order-2", "order_status"), "answer": ""}]
    chosen = calibration.pick(turns, {"troubleshooting": 4, "order_status": 2})

    ts = [t for t in chosen if t["category"] == "troubleshooting"]
    assert len(ts) == 4 and {t["version"] for t in ts} == {"v1", "v1.1"}
    assert len({(t["version"], t["row"]) for t in ts}) == 4  # one answer per row and version
    # An empty answer (a failed request) is never labelled
    assert [t["row"] for t in chosen if t["category"] == "order_status"] == ["order-1"]
    assert calibration.pick(turns, {"troubleshooting": 4}) == calibration.pick(turns, {"troubleshooting": 4})


def test_report_counts_agreement_and_lists_disagreements():
    items = [{"id": i} for i in "abcde"]
    human = {"a": True, "b": True, "c": False, "d": False, "e": True}
    judged = {"a": True, "b": False, "c": False, "d": True, "e": None}
    result = calibration.report(
        items,
        {k: {"faithful": v} for k, v in human.items()},
        {k: {"faithful": v} for k, v in judged.items()},
    )
    assert result["n"] == 4 and result["judge_failed"] == ["e"]
    assert result["agreement"] == 0.5
    assert result["confusion"] == {"human faithful / judge faithful": 1, "human faithful / judge unfaithful": 1,
                                   "human unfaithful / judge faithful": 1, "human unfaithful / judge unfaithful": 1}
    assert [d["id"] for d in result["disagreements"]] == ["b", "d"]

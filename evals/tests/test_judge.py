"""Unit tests: the faithfulness judge and its calibration, against a fake model server."""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

import calibration
import claude_judge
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

    assert verdict == {"faithful": False, "unsupported_claims": ["charge it for 30 minutes"],
                       "usage": {"input_tokens": 10, "output_tokens": 10}}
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


# ---------------------------------------------------------------- Claude judge

def fake_claude(text: str, stop_reason: str = "end_turn", model: str = claude_judge.CLAUDE_MODEL,
                seen: list | None = None):
    """An AsyncAnthropic whose requests go to a handler here, not the API."""
    import httpx2
    from anthropic import AsyncAnthropic

    def handler(request):
        if seen is not None:
            seen.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        return httpx2.Response(200, json={
            "id": "msg_x", "type": "message", "role": "assistant", "model": model,
            "content": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": text}],
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1200, "output_tokens": 80},
        })
    return AsyncAnthropic(api_key="test", http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))


def test_claude_judge_gets_the_same_prompt_and_schema():
    seen = []
    client = fake_claude(json.dumps({"unsupported_claims": ["charge it for 30 minutes"], "verdict": "unfaithful"}),
                         seen=seen)
    verdict = asyncio.run(claude_judge.judge(client, "My VitaFit screen froze",
                                             "Charge it for 30 minutes, then reset it.", GUIDE, ["Hi"]))

    assert verdict == {"faithful": False, "unsupported_claims": ["charge it for 30 minutes"],
                       "served_by": claude_judge.CLAUDE_MODEL, "usage": {"input_tokens": 1200, "output_tokens": 80}}
    body = seen[0]["body"]
    assert body["messages"][0]["content"] == judge.build_prompt(
        "My VitaFit screen froze", "Charge it for 30 minutes, then reset it.", GUIDE, ["Hi"])
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"] == {"effort": "medium",
                                     "format": {"type": "json_schema", "schema": judge.VERDICT_SCHEMA}}
    assert body["thinking"] == {"type": "adaptive"}
    assert "temperature" not in body  # Opus 5.5 rejects sampling settings
    assert body["fallbacks"] == "default"
    assert claude_judge.FALLBACK_BETA in seen[0]["headers"]["anthropic-beta"]


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_claude_judge_without_a_whole_verdict_is_an_error(stop_reason):
    client = fake_claude('{"unsupported_claims": [', stop_reason=stop_reason)
    with pytest.raises(RuntimeError, match=stop_reason):
        asyncio.run(claude_judge.judge(client, "q", "a", GUIDE))


def test_calibration_keeps_which_model_answered_only_when_it_was_a_fallback(monkeypatch):
    answer = json.dumps({"unsupported_claims": [], "verdict": "faithful"})
    items = [{"id": "v1/a", "question": "q", "answer": "a", "tool_calls": GUIDE, "previous_turns": []}]

    monkeypatch.setattr(claude_judge, "claude_client", lambda: fake_claude(answer))
    [ours] = asyncio.run(calibration.run_judge(items, None, False, judge="claude"))
    assert ours["faithful"] is True and "served_by" not in ours and ours["model"] == "claude-opus-5-5"

    monkeypatch.setattr(claude_judge, "claude_client", lambda: fake_claude(answer, model="claude-opus-4-8"))
    [fallback] = asyncio.run(calibration.run_judge(items, None, False, judge="claude"))
    assert fallback["served_by"] == "claude-opus-4-8"
    assert calibration.report(items, {"v1/a": {"faithful": True}},
                              {"v1/a": fallback})["served_by_another_model"] == {"v1/a": "claude-opus-4-8"}


def test_judgement_files_are_named_by_model_and_setting():
    path = calibration.judgements_path
    assert path(judge.JUDGE_MODEL, False, "1").name == "judgements-deepseek-v4-pro-0813-prompt1.jsonl"
    assert path(judge.JUDGE_MODEL, True, "2").name == "judgements-deepseek-v4-pro-0813-prompt2-thinking.jsonl"
    # Two Claude models are two judges: each keeps its own verdicts
    assert path("claude-opus-5-5", False, "1").name == "judgements-claude-opus-5-5-prompt1.jsonl"
    assert path("claude-opus-5-6", False, "1").name == "judgements-claude-opus-5-6-prompt1.jsonl"


def test_calibration_asks_the_model_it_was_given(monkeypatch):
    seen = []
    answer = json.dumps({"unsupported_claims": [], "verdict": "faithful"})
    monkeypatch.setattr(claude_judge, "claude_client", lambda: fake_claude(answer, model="claude-opus-5-6", seen=seen))
    items = [{"id": "v1/a", "question": "q", "answer": "a", "tool_calls": GUIDE, "previous_turns": []}]
    [verdict] = asyncio.run(calibration.run_judge(items, None, False, judge="claude", model="claude-opus-5-6"))
    assert seen[0]["body"]["model"] == "claude-opus-5-6"
    assert verdict["model"] == "claude-opus-5-6" and "served_by" not in verdict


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


def test_compare_puts_each_judge_run_on_one_line():
    items = [{"id": k} for k in "abcd"]
    labels = {"a": {"faithful": True}, "b": {"faithful": False}, "c": {"faithful": False}, "d": {"faithful": True}}
    usage = {"input_tokens": 1000, "output_tokens": 100}
    runs = {
        "claude-prompt1": [{"id": k, "faithful": labels[k]["faithful"], "usage": usage} for k in "abcd"],
        "deepseek-prompt1": [{"id": "a", "faithful": True}, {"id": "b", "faithful": True},
                             {"id": "c", "faithful": False}, {"id": "d", "faithful": None, "error": "402"}],
    }
    claude, deepseek = calibration.compare(items, labels, runs)
    assert claude == {"run": "claude-prompt1", "n": 4, "kappa": 1.0, "agreement": 1.0,
                      "passed_what_human_failed": 0, "failed_what_human_passed": 0, "judge_failed": 0,
                      "tokens_per_verdict": {"input": 1000, "output": 100}}
    assert (deepseek["n"], deepseek["passed_what_human_failed"], deepseek["judge_failed"]) == (3, 1, 1)
    assert deepseek["tokens_per_verdict"] is None


# ---------------------------------------------------------------- calibration in Weave

def test_calibration_rows_carry_the_persons_label_and_skip_unlabelled_answers():
    items = [{"id": k, "version": "v1", "category": "inventory", "question": "q", "previous_turns": [],
              "answer": "a", "tool_calls": GUIDE} for k in "ab"]
    [row] = calibration.calibration_rows(items, {"a": {"faithful": False, "note": "made up a price"}})
    assert (row["id"], row["human_faithful"], row["human_note"]) == ("a", False, "made up a price")
    assert row["tool_calls"] == GUIDE


def test_agreement_scorer_flags_the_costly_cell_and_summarizes_as_kappa():
    scorer = calibration.HumanAgreement()
    passed_bad = scorer.score(output={"faithful": True}, human_faithful=False)
    assert passed_bad["agrees"] is False and passed_bad["passed_what_human_failed"] is True
    failed = scorer.score(output={"faithful": None, "error": "402"}, human_faithful=True)
    assert failed["judge_failed"] is True and failed["agrees"] is None

    # The worked example: human 30 faithful / 10 not; judge agrees on 28 + 6
    rows = ([scorer.score(output={"faithful": True}, human_faithful=True)] * 28
            + [scorer.score(output={"faithful": False}, human_faithful=True)] * 2
            + [scorer.score(output={"faithful": True}, human_faithful=False)] * 4
            + [scorer.score(output={"faithful": False}, human_faithful=False)] * 6 + [failed])
    summary = scorer.summarize(rows)
    assert (summary["n"], summary["judge_failed"], summary["passed_what_human_failed"]) == (40, 1, 4)
    assert summary["kappa"] == pytest.approx(0.5714, abs=1e-3)
    assert summary["agreement"] == pytest.approx(0.85)


def test_a_replayed_judge_returns_the_saved_verdicts(tmp_path):
    saved = tmp_path / "judgements.jsonl"
    calibration.write_jsonl(saved, [{"id": "v1/a", "faithful": False, "unsupported_claims": ["$399"]}])
    judge_model = calibration.CalibrationJudge(model_id=judge.JUDGE_MODEL, replay_file=str(saved))
    ask = dict(question="q", answer="a", tool_calls=GUIDE, previous_turns=[])
    assert asyncio.run(judge_model.predict(id="v1/a", **ask))["unsupported_claims"] == ["$399"]
    assert asyncio.run(judge_model.predict(id="v1/b", **ask))["faithful"] is None


def test_a_live_judge_asks_its_model(monkeypatch):
    seen = []
    monkeypatch.setattr(claude_judge, "claude_client", lambda: fake_claude(
        json.dumps({"unsupported_claims": [], "verdict": "faithful"}), model="claude-opus-5-6", seen=seen))
    judge_model = calibration.CalibrationJudge(judge="claude", model_id="claude-opus-5-6")
    verdict = asyncio.run(judge_model.predict(id="v1/a", question="q", answer="a", tool_calls=GUIDE,
                                              previous_turns=[]))
    assert verdict["faithful"] is True and seen[0]["body"]["model"] == "claude-opus-5-6"

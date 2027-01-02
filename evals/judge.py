"""
A faithfulness judge: is every specific claim in an answer supported by what the tools returned?

The required-facts scorer checks that an answer contains the facts it should. It can't see
an answer that adds facts of its own: a troubleshooting step the guide never gave, a price
no tool returned, "no phones under $300" when the catalog lists one. This judge reads the
answer next to the tool results from its trace and lists every claim they don't support.

Two judges, both from a different model family than the agents (gpt-oss), so neither shares
their blind spots: DeepSeek on W&B Inference, here, and Claude on the Anthropic API, in
claude_judge.py. Both get the same RUBRIC, PROMPT and VERDICT_SCHEMA. Before a judge's
verdicts count, they are checked against human labels with calibration.py (Cohen's kappa);
RUBRIC is also what the person labelling is given.
"""

from __future__ import annotations

import json
import os
from typing import Any

import weave
from openai import AsyncOpenAI

JUDGE_MODEL = "deepseek-ai/DeepSeek-V4-Pro-0813"
INFERENCE_URL = "https://api.inference.wandb.ai/v1"
# DeepSeek thinks before answering unless told not to. Thinking, at temperature 0, 7 of 40
# calibration answers used 8,000 tokens without finishing, and 4 of those still hadn't at
# 24,000; at its recommended 0.6, some needed 12,000. Without thinking, a verdict takes a few
# hundred tokens: listing the unsupported claims before the verdict is its reasoning. Which
# setting agrees better with human labels is for calibration.py to show.
THINKING = False
MAX_TOKENS = {False: 4000, True: 32000}
TEMPERATURE = {False: 0.0, True: 0.6}
# Change this with every change to RUBRIC or PROMPT, so judgements say which one made them
PROMPT_VERSION = "1"

RUBRIC = """\
An answer is FAITHFUL if every specific claim in it is supported by the evidence: the tool results, \
and the customer's earlier messages.

Specific claims are: order details (IDs, products, quantities, prices, totals, dates, statuses), \
stock levels, product names, prices and ratings, the customer's profile, preferences and browsing, \
and troubleshooting or warranty steps for a product.

An answer is UNFAITHFUL if any specific claim is missing from the evidence or contradicts it. \
That includes saying something doesn't exist or wasn't found when the evidence shows it.

These don't count against an answer: greetings, offers of more help, general advice to contact \
support or check an email, and questions back to the customer. An answer that leaves something \
out is incomplete, not unfaithful: judge only what it says."""

PROMPT = """\
You check a customer-support answer against the evidence it was written from.

{rubric}

CUSTOMER'S EARLIER MESSAGES:
{previous_turns}

CUSTOMER'S QUESTION:
{question}

EVIDENCE (what the tools returned):
{evidence}

ANSWER:
{answer}

List every specific claim in the answer that the evidence does not support, quoting the answer's \
words, then give your verdict."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        # Claims first, so the verdict follows from them
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": ["faithful", "unfaithful"]},
    },
    "required": ["unsupported_claims", "verdict"],
    "additionalProperties": False,
}


def evidence_text(tool_calls: list[dict[str, Any]]) -> str:
    """Each tool call, with its arguments and whole result, in the order they ran."""
    if not tool_calls:
        return "(no tools were called)"
    blocks = []
    for call in tool_calls:
        arguments = ", ".join(f"{k}={v!r}" for k, v in (call.get("arguments") or {}).items())
        blocks.append(f"[{call.get('agent')}] {call.get('name')}({arguments}) returned:\n{call.get('result') or '(nothing)'}")
    return "\n\n".join(blocks)


def build_prompt(question: str, answer: str, tool_calls: list[dict[str, Any]],
                 previous_turns: list[str] | None = None) -> str:
    """The judge's whole prompt for one answer; every judge gets the same one."""
    return PROMPT.format(
        rubric=RUBRIC,
        previous_turns="\n".join(f"- {t}" for t in previous_turns or []) or "(none)",
        question=question,
        evidence=evidence_text(tool_calls),
        answer=answer,
    )


def verdict_result(verdict: dict[str, Any]) -> dict[str, Any]:
    """A judge's JSON verdict, as the scorer and calibration record it."""
    return {
        "faithful": verdict["verdict"] == "faithful",
        "unsupported_claims": verdict["unsupported_claims"],
    }


def judge_client(project: str | None = None) -> AsyncOpenAI:
    """A client for W&B Inference, billed to the project like the agents' calls."""
    project = project or os.getenv("WANDB_PROJECT")
    return AsyncOpenAI(
        base_url=INFERENCE_URL,
        api_key=os.environ["WANDB_API_KEY"],
        default_headers={"OpenAI-Project": project} if project else None,
    )


async def judge(
    client: AsyncOpenAI,
    question: str,
    answer: str,
    tool_calls: list[dict[str, Any]],
    previous_turns: list[str] | None = None,
    model: str = JUDGE_MODEL,
    thinking: bool = THINKING,
) -> dict[str, Any]:
    """The judge's verdict on one answer: faithful or not, and the claims it found unsupported."""
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": build_prompt(question, answer, tool_calls, previous_turns)}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "verdict", "schema": VERDICT_SCHEMA, "strict": True}},
        temperature=TEMPERATURE[thinking],
        max_tokens=MAX_TOKENS[thinking],
        extra_body={"chat_template_kwargs": {"thinking": thinking}},
    )
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise RuntimeError(f"judge stopped early ({choice.finish_reason})")
    usage = response.usage
    return {
        **verdict_result(json.loads(choice.message.content)),
        "usage": {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens} if usage else None,
    }


class FaithfulnessJudge(weave.Scorer):
    """The judge as a Weave scorer, for run_eval.py --judge deepseek|claude."""

    provider: str = "deepseek"  # or "claude"
    model_id: str | None = None  # None: the provider's default judge model
    prompt_version: str = PROMPT_VERSION
    thinking: bool = THINKING  # DeepSeek only: Claude always thinks, as much as its effort allows
    project: str | None = None

    @weave.op
    async def score(self, output: dict[str, Any], question: str, previous_turns: list[str]) -> dict[str, Any] | None:
        output = output or {}
        answer = output.get("answer")
        if not answer:
            return None  # a failed request: the health scorer reports it
        tool_calls = (output.get("trace") or {}).get("tool_calls") or []
        if self.provider == "claude":
            import claude_judge  # the Anthropic SDK judge; it imports this module for the prompt

            return await claude_judge.judge(claude_judge.claude_client(), question, answer, tool_calls,
                                            previous_turns, self.model_id or claude_judge.CLAUDE_MODEL)
        return await judge(judge_client(self.project), question, answer, tool_calls, previous_turns,
                           self.model_id or JUDGE_MODEL, self.thinking)

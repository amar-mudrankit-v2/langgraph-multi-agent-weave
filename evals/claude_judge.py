"""
The faithfulness judge on Claude, through the Anthropic API: a second judge to calibrate
against the same human labels as the DeepSeek one in judge.py.

It gets judge.py's RUBRIC, PROMPT and VERDICT_SCHEMA unchanged, so the two judges differ only
in the model. calibration.py compares them: agreement with the labels, answers passed that a
person failed, and tokens per verdict.

Credentials come from the environment: ANTHROPIC_API_KEY, or an `ant auth login` profile.
"""

from __future__ import annotations

import json
from typing import Any

from anthropic import AsyncAnthropic

from judge import VERDICT_SCHEMA, build_prompt, verdict_result

CLAUDE_MODEL = "claude-opus-5-5"
# Opus 5.5 always thinks; effort sets how much. Its default is medium: say so, so a change
# of default doesn't silently change the judge.
EFFORT = "medium"
MAX_TOKENS = 16000
# If Claude declines a request, the API reruns it on another model within the same call.
# A verdict from another model is another judge, so served_by records which model answered.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def claude_client() -> AsyncAnthropic:
    return AsyncAnthropic()


async def judge(
    client: AsyncAnthropic,
    question: str,
    answer: str,
    tool_calls: list[dict[str, Any]],
    previous_turns: list[str] | None = None,
    model: str = CLAUDE_MODEL,
    effort: str = EFFORT,
) -> dict[str, Any]:
    """Claude's verdict on one answer: faithful or not, and the claims it found unsupported."""
    response = await client.beta.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        betas=[FALLBACK_BETA],
        fallbacks="default",
        thinking={"type": "adaptive"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        messages=[{"role": "user", "content": build_prompt(question, answer, tool_calls, previous_turns)}],
    )
    # max_tokens, refusal (from every model tried) or schema_enforcement_failed: no verdict
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"judge stopped early ({response.stop_reason})")
    text = next(block.text for block in reversed(response.content) if block.type == "text")
    return {
        **verdict_result(json.loads(text)),
        "served_by": response.model,
        "usage": {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens},
    }

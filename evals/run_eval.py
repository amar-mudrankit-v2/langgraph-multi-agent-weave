"""Run the golden dataset through the running agents and score it in Weave.

    WANDB_PROJECT=<entity>/<project> AGENT_VERSION=v1 scripts/run_agents.sh start
    WANDB_PROJECT=<entity>/<project> python evals/run_eval.py --version v1
    scripts/run_agents.sh stop

Each row is sent to the supervisor as a customer would send it, in a new
conversation. The harness then reads the turn's trace back from Weave, so the
scorers can check the sub-agents and tools used, not only the reply. Results
are a Weave Evaluation of the model "support-agents" at this version; run
another version on the same dataset and compare the two in Weave.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("WANDB_ERROR_REPORTING", "false")

import httpx  # noqa: E402
import weave  # noqa: E402

import dataset  # noqa: E402
import judge  # noqa: E402
import scorers  # noqa: E402
import traces  # noqa: E402
from publish_dataset import DATASET_NAME  # noqa: E402

# Must differ from the dataset's name: Weave keeps one type of object per name
EVALUATION_NAME = "support-agents-golden-eval"


class SupportAgents(weave.Model):
    """The five services, reached through the supervisor's HTTP API.

    The attributes describe what is running, so Weave records each version
    and model as its own version of this Model. They don't change what runs:
    the services do, so predict checks the trace's version label against
    agent_version.
    """

    url: str = "http://localhost:8000"
    agent_version: str = "v1"
    llm_model: str = "openai/gpt-oss-120b"
    project: str = ""
    timeout_s: float = 300.0

    async def _ask(self, client: httpx.AsyncClient, conversation_id: str, customer_id: str | None,
                   message: str) -> httpx.Response:
        body = {"customer_message": message, "session_id": conversation_id, "customer_id": customer_id}
        return await client.post(f"{self.url}/process", json=body, timeout=self.timeout_s)

    @weave.op
    async def predict(self, id: str, question: str, customer_id: str | None,
                      previous_turns: list[str]) -> dict[str, Any]:
        # A new conversation every time: memory persists in PostgreSQL by ID
        conversation_id = f"eval-{self.agent_version}-{id}-{uuid.uuid4().hex[:8]}"
        output: dict[str, Any] = {"conversation_id": conversation_id, "answer": "", "http_status": None,
                                  "error": None, "latency_s": None, "trace": {"found": False}}
        async with httpx.AsyncClient() as client:
            try:
                for turn in previous_turns:
                    (await self._ask(client, conversation_id, customer_id, turn)).raise_for_status()
                started = time.monotonic()
                response = await self._ask(client, conversation_id, customer_id, question)
                output["latency_s"] = round(time.monotonic() - started, 2)
                output["http_status"] = response.status_code
                if response.is_success:
                    output["answer"] = response.json().get("response", "")
                else:
                    output["error"] = f"HTTP {response.status_code}"
            except httpx.HTTPError as e:
                output["error"] = f"{type(e).__name__}: {e}"

            try:
                spans = await traces.wait_for_turn(client, self.project, conversation_id,
                                                   turns=len(previous_turns) + 1)
                output["trace"] = traces.summarize(spans)
            except httpx.HTTPError as e:
                output["trace"] = {"found": False, "fetch_error": f"{type(e).__name__}: {e}"}

        running = output["trace"].get("agent_version")
        if running and running != self.agent_version:
            raise RuntimeError(f"the services run AGENT_VERSION={running}, but this run is labelled "
                               f"{self.agent_version}; restart them or pass --version {running}")
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT"), help="W&B <entity>/<project>")
    parser.add_argument("--url", default="http://localhost:8000", help="the supervisor")
    parser.add_argument("--version", default=os.getenv("AGENT_VERSION", "v1"),
                        help="the AGENT_VERSION the services run")
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
                        help="the LLM the services use (a label)")
    parser.add_argument("--trials", type=int, default=3, help="runs per question")
    parser.add_argument("--parallel", type=int, default=4, help="questions in flight at once")
    parser.add_argument("--only", nargs="*", help="row ids to run (default: all)")
    parser.add_argument("--judge", nargs="?", const="deepseek", choices=["deepseek", "claude"],
                        help="also score faithfulness with this LLM judge (default deepseek); calibrate it first")
    parser.add_argument("--judge-model", help="the judge's model (default: the judge's own), e.g. claude-opus-5-6")
    args = parser.parse_args()
    if not args.project:
        parser.error("set WANDB_PROJECT or pass --project")

    rows = dataset.load()
    if args.only:
        unknown = set(args.only) - {r.id for r in rows}
        if unknown:
            parser.error(f"unknown row ids: {sorted(unknown)}")
        rows = [r for r in rows if r.id in args.only]

    # Weave runs 20 rows at once by default; the agents run on one machine and
    # latency is a score, so keep the load small and the same for every version
    os.environ["WEAVE_PARALLELISM"] = str(args.parallel)
    weave.init(args.project, settings={"implicitly_patch_integrations": False})
    golden = weave.Dataset(name=DATASET_NAME, rows=dataset.as_weave_rows(rows))
    if not args.only:
        golden = weave.publish(golden).get()  # the same version unless the file changed

    model = SupportAgents(url=args.url, agent_version=args.version, llm_model=args.model, project=args.project)
    evaluation = weave.Evaluation(
        name=EVALUATION_NAME, dataset=golden, trials=args.trials,
        scorers=scorers.ALL + ([judge.FaithfulnessJudge(provider=args.judge, model_id=args.judge_model, project=args.project)] if args.judge else []),
        evaluation_name=f"{args.version} · {args.model}",
    )
    summary = asyncio.run(evaluation.evaluate(model))
    print(format_summary(summary))


def format_summary(summary: dict[str, Any]) -> str:
    """The headline numbers, one per line."""
    picks = [
        ("routing", "f1", "mean"), ("routing", "exact", "true_fraction"),
        ("tool_calls", "recall", "mean"), ("required_facts", "fraction", "mean"),
        ("required_facts", "all_present", "true_fraction"), ("privacy", "passed", "true_fraction"),
        ("retrieval", "hit_at_3", "true_fraction"), ("health", "request_failed", "true_fraction"),
        ("health", "silent_failure", "true_fraction"), ("health", "truncated", "true_fraction"),
        ("usage", "latency_s", "mean"), ("usage", "cost_usd", "mean"),
    ]
    lines = []
    for scorer, field, stat in picks:
        value = ((summary.get(scorer) or {}).get(field) or {}).get(stat)
        digits = 6 if field == "cost_usd" else 3
        text = "n/a" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)
        lines.append(f"{scorer}.{field} ({stat.replace('_', ' ')}): {text}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

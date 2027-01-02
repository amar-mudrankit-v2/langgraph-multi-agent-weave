"""
Calibrate the faithfulness judge against human labels.

    python evals/calibration.py sample  --evaluation v1=<call id> --evaluation v1.1=<call id>
    (label calibration/sample.jsonl by hand into calibration/labels.jsonl)
    python evals/calibration.py judge  --judge deepseek      (or claude; --model for another model
                                                             of that provider; --thinking for DeepSeek's)
    python evals/calibration.py report --judge deepseek      (the same --model and --thinking)
    python evals/calibration.py compare                     (every judge run, side by side)

- sample: picks answers from finished evaluations, spread over categories and versions, and
  reads each one's tool results back from its trace: the same evidence the judge gets.
- judge: runs the judge on every sampled answer.
- report: compares one judge with the human labels: agreement, Cohen's kappa, and every
  disagreement, so the rubric or prompt can be fixed where the judge goes wrong.
- compare: one line per judge run: kappa, the answers it passed that the person failed,
  failures, and tokens per verdict, to choose a judge on evidence.

Only the human labels decide whether the judge is right: keep them fixed while the prompt
changes, or the judge is being tuned to its own mistakes.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import httpx

EVALS = Path(__file__).resolve().parent
sys.path.insert(0, str(EVALS))

import judge as judge_module  # noqa: E402
import traces  # noqa: E402

JUDGES = ("deepseek", "claude")

CALIBRATION = EVALS / "calibration"
SAMPLE = CALIBRATION / "sample.jsonl"
LABELS = CALIBRATION / "labels.jsonl"

# Answers per category: 40 in all, weighted to where the agents make claims of their own
QUOTAS = {
    "troubleshooting": 9, "order_status": 7, "recommendation": 6, "multi_intent": 5,
    "personalization": 4, "inventory": 4, "conversation": 3, "adversarial": 2,
}


# ---------------------------------------------------------------- agreement

def cohen_kappa(human: list[bool], judge: list[bool]) -> float | None:
    """
    Agreement beyond chance: (observed - chance) / (1 - chance). None when chance agreement
    is certain (everyone gave the same label), where kappa says nothing.
    """
    if len(human) != len(judge) or not human:
        raise ValueError("need two label lists of the same, non-zero length")
    n = len(human)
    observed = sum(h == j for h, j in zip(human, judge)) / n
    human_yes, judge_yes = sum(human) / n, sum(judge) / n
    chance = human_yes * judge_yes + (1 - human_yes) * (1 - judge_yes)
    if chance == 1:
        return None
    return (observed - chance) / (1 - chance)


def report(items: list[dict], labels: dict[str, dict], judgements: dict[str, dict]) -> dict[str, Any]:
    """How the judge compares with the human labels, on the items both have a verdict for."""
    labelled = [i for i in items if i["id"] in labels]
    failed = [i["id"] for i in labelled if i["id"] in judgements and judgements[i["id"]].get("faithful") is None]
    both = [i for i in labelled if i["id"] in judgements and i["id"] not in failed]
    human = [labels[i["id"]]["faithful"] for i in both]
    judged = [judgements[i["id"]]["faithful"] for i in both]
    confusion = collections.Counter(
        ("faithful" if h else "unfaithful", "faithful" if j else "unfaithful") for h, j in zip(human, judged))
    return {
        "n": len(both),
        "judge_failed": failed,
        # Claude's API can rerun a request it declines on another model: that verdict isn't this judge's
        "served_by_another_model": {i: j["served_by"] for i, j in judgements.items() if j.get("served_by")},
        "agreement": sum(h == j for h, j in zip(human, judged)) / len(both) if both else None,
        "kappa": cohen_kappa(human, judged) if both else None,
        # (human, judge) -> count; the judge passing what the human failed is the costly cell
        "confusion": {f"human {h} / judge {j}": n for (h, j), n in sorted(confusion.items())},
        "disagreements": [
            {"id": i["id"], "human": labels[i["id"]], "judge": judgements[i["id"]]}
            for i, h, j in zip(both, human, judged) if h != j
        ],
    }


# ---------------------------------------------------------------- sample

def pick(turns: list[dict], quotas: dict[str, int] = QUOTAS, seed: int = 7) -> list[dict]:
    """
    One answer per (version, row), up to each category's quota, alternating versions so
    both sides of the comparison are labelled. Deterministic for a given seed.
    """
    first = {}
    for t in sorted(turns, key=lambda t: (t["version"], t["row"], t["conversation_id"])):
        if t.get("answer"):
            first.setdefault((t["version"], t["row"]), t)
    rng = random.Random(seed)
    chosen = []
    for category, quota in quotas.items():
        by_version = collections.defaultdict(list)
        for t in first.values():
            if t["category"] == category:
                by_version[t["version"]].append(t)
        for pool in by_version.values():
            pool.sort(key=lambda t: t["row"])
            rng.shuffle(pool)
        versions = sorted(by_version)
        rows_taken: set[str] = set()
        while quota and any(by_version.values()):
            for version in versions:
                pool = by_version[version]
                # Prefer a row not yet taken from the other version, for variety
                nxt = next((t for t in pool if t["row"] not in rows_taken), pool[0] if pool else None)
                if nxt is None or not quota:
                    continue
                pool.remove(nxt)
                rows_taken.add(nxt["row"])
                chosen.append(nxt)
                quota -= 1
    return chosen


def evaluation_turns(project: str, evaluations: dict[str, str]) -> list[dict]:
    """Every scored turn of the given evaluations, with its conversation ID."""
    import weave

    client = weave.init(project, settings={"implicitly_patch_integrations": False})
    turns = []
    for version, call_id in evaluations.items():
        for call in client.get_calls(filter={"parent_ids": [call_id]}, limit=1000):
            if "predict_and_score" not in call.op_name or not call.output:
                continue
            example, output = call.inputs["example"], call.output["output"]
            turns.append({
                "version": version, "row": example["id"], "category": example["category"],
                "question": example["question"], "previous_turns": list(example["previous_turns"] or []),
                "customer_id": example["customer_id"], "conversation_id": output["conversation_id"],
                "answer": output["answer"],
            })
    return turns


async def with_evidence(project: str, chosen: list[dict]) -> list[dict]:
    """Each chosen answer with the tool results from its conversation's trace."""
    items = []
    async with httpx.AsyncClient(timeout=60) as client:
        for t in chosen:
            spans = await traces.fetch_spans(client, project, t["conversation_id"])
            calls = traces.summarize(spans).get("tool_calls", [])
            items.append({
                "id": f"{t['version']}/{t['row']}",
                **{k: t[k] for k in ("version", "row", "category", "customer_id", "previous_turns", "question",
                                     "answer", "conversation_id")},
                "tool_calls": [{k: c[k] for k in ("agent", "name", "arguments", "result")} for c in calls],
            })
    return items


# ---------------------------------------------------------------- files

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def default_model(judge: str) -> str:
    if judge == "claude":
        import claude_judge

        return claude_judge.CLAUDE_MODEL
    return judge_module.JUDGE_MODEL


def judgements_path(model: str, thinking: bool = False, prompt_version: str = judge_module.PROMPT_VERSION) -> Path:
    """One file per judge model and setting, so each can be compared with the same labels."""
    name = model.split("/")[-1].lower()  # deepseek-ai/DeepSeek-V4-Pro-0813 -> deepseek-v4-pro-0813
    return CALIBRATION / f"judgements-{name}-prompt{prompt_version}{'-thinking' if thinking else ''}.jsonl"


async def run_judge(items: list[dict], project: str | None, thinking: bool, judge: str = "deepseek",
                    model: str | None = None, parallel: int = 6) -> list[dict]:
    model = model or default_model(judge)
    if judge == "claude":
        import claude_judge

        client = claude_judge.claude_client()

        def ask(item):
            return claude_judge.judge(client, item["question"], item["answer"], item["tool_calls"],
                                      item["previous_turns"], model)
    else:
        client = judge_module.judge_client(project)

        def ask(item):
            return judge_module.judge(client, item["question"], item["answer"], item["tool_calls"],
                                      item["previous_turns"], model, thinking)
    gate = asyncio.Semaphore(parallel)

    async def one(item):
        async with gate:
            record = {"id": item["id"], "judge": judge, "model": model, "prompt_version": judge_module.PROMPT_VERSION,
                      "thinking": thinking if judge == "deepseek" else None}
            try:
                verdict = await ask(item)
            except Exception as e:  # a judge that can't answer is a result too: report counts it
                return {**record, "faithful": None, "error": f"{type(e).__name__}: {e}"}
            if verdict.get("served_by") == model:
                verdict.pop("served_by")  # only kept when another model answered
            return {**record, **verdict}

    return await asyncio.gather(*[one(i) for i in items])


def compare(items: list[dict], labels: dict[str, dict], runs: dict[str, list[dict]]) -> list[dict[str, Any]]:
    """One row per judge run: how it agrees with the labels, and what a verdict costs in tokens."""
    rows = []
    for name, judgements in sorted(runs.items()):
        r = report(items, labels, {j["id"]: j for j in judgements})
        usage = [j["usage"] for j in judgements if j.get("usage")]
        rows.append({
            "run": name,
            "n": r["n"],
            "kappa": None if r["kappa"] is None else round(r["kappa"], 2),
            "agreement": None if r["agreement"] is None else round(r["agreement"], 2),
            "passed_what_human_failed": r["confusion"].get("human unfaithful / judge faithful", 0),
            "failed_what_human_passed": r["confusion"].get("human faithful / judge unfaithful", 0),
            "judge_failed": len(r["judge_failed"]),
            "tokens_per_verdict": {
                "input": round(sum(u["input_tokens"] for u in usage) / len(usage)),
                "output": round(sum(u["output_tokens"] for u in usage) / len(usage)),
            } if usage else None,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sample", "judge", "report", "compare"])
    parser.add_argument("--project", default=os.getenv("WANDB_PROJECT"))
    parser.add_argument("--evaluation", action="append", default=[], metavar="VERSION=CALL_ID",
                        help="an Evaluation.evaluate call to sample from (sample only; repeat for each version)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--judge", choices=JUDGES, default="deepseek", help="which judge (judge, report)")
    parser.add_argument("--model", help="the judge's model, e.g. claude-opus-5-6 (default: the judge's own)")
    parser.add_argument("--thinking", action="store_true",
                        help="let the DeepSeek judge think before answering (judge, report)")
    args = parser.parse_args()
    model = args.model or default_model(args.judge)
    thinking = args.thinking and args.judge == "deepseek"  # Claude always thinks: no separate setting

    if args.command == "sample":
        evaluations = dict(e.split("=", 1) for e in args.evaluation)
        chosen = pick(evaluation_turns(args.project, evaluations), seed=args.seed)
        items = asyncio.run(with_evidence(args.project, chosen))
        write_jsonl(SAMPLE, items)
        print(f"{len(items)} answers -> {SAMPLE}")
    elif args.command == "judge":
        items = read_jsonl(SAMPLE)
        path = judgements_path(model, thinking)
        judgements = asyncio.run(run_judge(items, args.project, thinking, args.judge, model))
        write_jsonl(path, judgements)
        verdicts = [j["faithful"] for j in judgements]
        print(f"{verdicts.count(True)} faithful, {verdicts.count(False)} unfaithful, {verdicts.count(None)} failed "
              f"-> {path}")
    elif args.command == "report":
        items = read_jsonl(SAMPLE)
        labels = {r["id"]: r for r in read_jsonl(LABELS)}
        judgements = {r["id"]: r for r in read_jsonl(judgements_path(model, thinking))}
        print(json.dumps(report(items, labels, judgements), indent=2, ensure_ascii=False))
    else:
        items = read_jsonl(SAMPLE)
        labels = {r["id"]: r for r in read_jsonl(LABELS)}
        runs = {p.stem.removeprefix("judgements-"): read_jsonl(p) for p in CALIBRATION.glob("judgements-*.jsonl")}
        for row in compare(items, labels, runs):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()

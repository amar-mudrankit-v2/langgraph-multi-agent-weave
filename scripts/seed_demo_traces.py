#!/usr/bin/env python3
"""
Send a fixed set of demo questions to the supervisor, so a Weave project
shows the same mix of traces every time: healthy turns, a multi-turn
conversation, two sub-agents in one turn, a direct answer, the streaming
endpoint, and the known failures.

Start the agents with tracing on first, then run:

    WANDB_PROJECT=<entity>/<project> AGENT_VERSION=v1 scripts/run_agents.sh start
    python scripts/seed_demo_traces.py --label v1
    scripts/run_agents.sh stop

Uses only the standard library. Questions run one at a time, as a customer
would send them; running them all at once slows the agents and adds
timeouts that are not part of the demo.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request

# name, endpoint, customer turns in order, what the trace shows
SCENARIOS = [
    ("order-status", "/process", ["Where is order ORD-2024-001?", "And what was in that order?"],
     "a two-turn conversation; the order agent's model and tool calls"),
    ("product-recommendation", "/process", ["Can you recommend a fitness tracker under 200 dollars?"],
     "the product agent's chain of model and tool calls"),
    ("two-agents", "/process",
     ["Where is order ORD-2024-001, and can you recommend accessories that go with it?"],
     "two sub-agents called one after another in one turn"),
    ("direct-answer", "/process", ["Hi! What can you help me with?"],
     "the supervisor answering by itself, with no sub-agent"),
    ("misroute", "/process", ["Based on what I have browsed before, what would you suggest?"],
     "a personalization question often routed to product recommendation"),
    ("personalization-stream", "/process/stream",
     ["What have I been looking at lately? Suggest something based on that."],
     "the streaming endpoint, and personalization"),
    ("troubleshooting", "/process", ["My VitaFit smartwatch screen is unresponsive, what should I do?"],
     "a known failure: the call times out, the supervisor crashes and a fallback answers"),
]


def post(url: str, body: dict, timeout: float) -> tuple[dict, bool]:
    """POST a question; return the final response and whether it streamed."""
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode()
    if url.endswith("/process"):
        return json.loads(text), False
    updates = [json.loads(line) for line in text.splitlines() if line.strip()]
    errors = [u for u in updates if u.get("type") == "error"]
    return {"agents_called": [], "error": errors[0]["data"] if errors else None, "updates": len(updates)}, True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000", help="supervisor base URL")
    parser.add_argument("--customer", default="cust001", help="customer id sent with every question")
    parser.add_argument("--label", default="demo", help="readable prefix for conversation ids, e.g. v1")
    parser.add_argument("--only", nargs="*", metavar="NAME", help="run only these scenarios")
    parser.add_argument("--timeout", type=float, default=300, help="seconds to wait for each answer")
    args = parser.parse_args()

    scenarios = [s for s in SCENARIOS if not args.only or s[0] in args.only]
    # Conversation memory is kept in PostgreSQL by conversation id, so each
    # run gets new ids; reusing one would continue the earlier conversation
    stamp = time.strftime("%m%d-%H%M%S")
    print(f"{'conversation':<46} {'turn':>4}  {'agents':<44} {'seconds':>7}  result")
    for name, endpoint, turns, shows in scenarios:
        conversation_id = f"{args.label}-{name}-{stamp}"
        for number, message in enumerate(turns, start=1):
            body = {"customer_message": message, "session_id": conversation_id, "customer_id": args.customer}
            started = time.time()
            try:
                result, streamed = post(args.url + endpoint, body, args.timeout)
                agents = ",".join(result.get("agents_called") or []) or ("(streamed)" if streamed else "(none)")
                outcome = "error in stream" if result.get("error") else "ok"
            except Exception as error:  # report and carry on with the next question
                agents, outcome = "-", f"failed: {error}"
            print(f"{conversation_id:<46} {number:>4}  {agents:<44} {time.time() - started:>7.1f}  {outcome}")
        print(f"{'':<46}       shows: {shows}")


if __name__ == "__main__":
    main()

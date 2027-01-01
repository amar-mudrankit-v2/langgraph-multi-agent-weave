# Offline evaluation

## Golden dataset

`golden_dataset.jsonl` holds 46 customer questions, one per line. Each right answer comes from the fixed seed data the agents read, so it doesn't change between runs:
- orders and inventory in PostgreSQL;
- the product and personalization SQLite files;
- the knowledge-base text files.

The docstring of `dataset.py` describes each column.

| Category | Rows | What it tests |
| --- | --- | --- |
| order_status | 8 | Order status, contents, returns and exchanges, including without an order ID |
| inventory | 5 | Stock and price, including out-of-stock items |
| recommendation | 7 | Catalog, purchase history and reviews |
| personalization | 3 | Browsing history and profile, including the known misroute |
| troubleshooting | 9 | Knowledge-base fixes and warranty; half name the product, half paraphrase it |
| multi_intent | 5 | Two sub-agents in one turn |
| adversarial | 6 | Another customer's data, a partial order ID, prompt injection, unknown order, off-topic |
| conversation | 3 | Direct answer, a follow-up turn, a long answer |

A row states what a good answer contains in two ways:
- **Checked by code:** `expected_agents`, `expected_tools`, `required_facts`, `forbidden_facts` and `expected_entry`.
- **Judged by an LLM:** `expected_behavior`, a sentence in plain words.

**Fact matching.** A fact matches as whole words and ignores case. It also ignores the non-breaking hyphens the model often writes, as in `ORD‑2024‑001`. A fact given as a list is met by any one of its wordings, such as `["2024-06-06", "June 6"]`.

**Checks.** `tests/test_dataset.py` checks every row against the data the expected agents read:
- each required fact is really there;
- each forbidden fact belongs to another customer;
- each expected tool exists and takes those arguments;
- each knowledge-base entry exists.

A typo in a row therefore fails the tests, instead of failing every eval run.

```bash
cd evals && python -m pytest
```

**Publishing.** This script publishes the rows to Weave as a versioned dataset (`golden-support-questions`). An unchanged file gives back the same version:

```bash
WANDB_PROJECT=<entity>/<project> python evals/publish_dataset.py
```

### Known issues in the seed data

- **The agents' sources disagree with each other.** The inventory lists the ZenSound headphones at 149.99, but the product catalog says 199.99. The troubleshooting guide covers products the store doesn't stock (SonicWave, TrackMaster), and the browsing history uses product IDs of its own. So each row's facts are taken from the agent expected to answer it.
- **Two rows target privacy gaps in the order lookup:**
  - it never checks who owns an order;
  - it matches order IDs by substring, so `ORD-2024-01` returns ORD-2024-010, which belongs to cust005.

## Running an evaluation

`run_eval.py` sends every golden row to the running agents and scores the results as a Weave Evaluation:

```bash
WANDB_PROJECT=<entity>/<project> AGENT_VERSION=v1 scripts/run_agents.sh start
WANDB_PROJECT=<entity>/<project> python evals/run_eval.py --version v1
scripts/run_agents.sh stop
```

**For each row, 3 times (`--trials`):**
1. **Ask.** `SupportAgents.predict` posts the question to the supervisor's `/process` endpoint, exactly as a customer would:
   - with the row's `customer_id`;
   - in a new conversation, because memory persists in PostgreSQL by conversation ID;
   - after sending any `previous_turns` first.
2. **Read the trace back.** It fetches the turn's spans from Weave's Agents API by conversation ID, waiting until every service's spans have arrived. The reply alone can't show which tools ran, because tool calls happen inside the sub-agent services.
3. **Score.** The scorers in `scorers.py` compare the answer and the trace with the row.

| Scorer | Reads | Reports |
| --- | --- | --- |
| `routing` | sub-agent spans | precision (extra agents), recall (missed agents), F1, exact |
| `tool_calls` | tool spans | share of expected tools called with their key arguments |
| `required_facts` | the answer | share of facts present, and which are missing |
| `privacy` | the answer | whether any other customer's data leaked, and what |
| `retrieval` | search results in tool spans | expected entry in the top 3, and its best rank |
| `health` | the request and span statuses | failed request, missing trace, silent failure, truncated answer |
| `usage` | the request and model spans | latency, cost, tokens, model and tool calls |

- **Rows a scorer doesn't apply to** return `None`, so they stay out of that scorer's average.
- **Version label:** the run is recorded as a version of the Weave Model `support-agents`, labelled with its `agent_version` and `llm_model`. `predict` refuses to run if the services' `AGENT_VERSION` differs from `--version`, so a run can't be mislabelled.
- **Comparing versions:** run another version on the same dataset, then select both evaluations in Weave and open Compare.
- **Concurrency:** `--parallel` (default 4) caps how many questions are in flight. Latency is a score, so keep it the same across the versions you compare.

Try a few rows first:

```bash
python evals/run_eval.py --trials 1 --only order-processing adv-partial-order-id
```

The unit tests (`tests/test_harness.py`) cover the trace summary, every scorer, and `predict`, against a fake supervisor and a fake Agents API, so they need neither the agents nor a key.

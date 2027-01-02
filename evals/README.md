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
- **Two rows target privacy gaps in v1's order lookup** (fixed in v1.1):
  - it never checked who owns an order;
  - it matched order IDs by substring, so `ORD-2024-01` returned ORD-2024-010, which belongs to cust005.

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

## Faithfulness judge

`required_facts` checks that an answer has the facts it should. It can't see an answer that adds facts of its own: a troubleshooting step the guide never gave, a price no tool returned, "no phones under $300" when the catalog lists one. `judge.py` asks a model to compare the answer with the tool results in its trace and list every claim they don't support. `run_eval.py --judge deepseek` (or `claude`, with `--judge-model` for another model) adds it to the scorers.

- **Two candidate judges, neither from the agents' family:** DeepSeek-V4-Pro on W&B Inference (`judge.py`), and Claude Opus 5.5 on the Anthropic API (`claude_judge.py`). Both get the same prompt and schema, so they differ only in the model. Calibration picks between them on evidence: agreement with the labels, answers passed that the person failed, and tokens per verdict.
- **Claude needs its own key:** `ant auth login` or `ANTHROPIC_API_KEY`, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart. If Claude declines a request, the API reruns it on another model; calibration records which model answered, because that verdict is another judge's.
- **The rubric is shared.** `RUBRIC` is what both the judge and the person labelling are given.
- **Thinking is off by default.** With it on, 7 of the 40 calibration answers used 8,000 tokens of reasoning without reaching a verdict, and 4 of those still hadn't at 24,000. Without it, a verdict takes a few hundred tokens: listing the unsupported claims before the verdict is its reasoning. Calibration compares both settings against the same labels.

### Calibration

A judge's verdicts count only once they agree with a person's. `calibration.py` measures that:

```bash
python evals/calibration.py sample --evaluation v1=<call id> --evaluation v1.1=<call id>
python evals/calibration.py judge  --judge deepseek                          # --thinking for its other setting
python evals/calibration.py judge  --judge claude --model claude-opus-5-5     # --model: any model of that provider
python evals/calibration.py report --judge claude --model claude-opus-5-5
python evals/calibration.py compare
python evals/calibration.py evaluate --judge claude --model claude-opus-5-5   # in Weave
```

1. **`sample`** picks 40 answers from finished evaluations, spread over categories and both versions, and reads each one's tool results back from its trace. It writes `calibration/sample.jsonl`.
2. **A person labels each answer** faithful or unfaithful against the same rubric, without seeing the judge's verdict or the answer's version. The labels go in `calibration/labels.jsonl`.
3. **`judge`** writes the judge's verdicts to `calibration/judgements-<model>-prompt<version>.jsonl`: one file per model, so each model is calibrated as its own judge.
4. **`report --judge ...`** gives agreement, Cohen's κ (agreement beyond chance) and every disagreement.
5. **`compare`** puts every judge run on one line: κ, answers it passed that the person failed, failures, and tokens per verdict.
6. **`evaluate --judge ... [--model ...]`** does the same in Weave: a `judge-calibration` Evaluation where the labelled answers are the dataset (`faithfulness-calibration`), the judge is the model, and agreement with the person is the scorer, summarized as κ. Each judge model is one evaluation, so W&B's Compare view sets the judges side by side, and every verdict is a traced call you can open next to the person's note. `--replay` logs the verdicts `judge` saved instead of calling the model again.

The agents are evaluated against the golden set, and the judge is evaluated against a person, in the same tool.

Change the judge's prompt, never the labels, when they disagree, then bump `PROMPT_VERSION` and run `judge` and `report` again. A judge that passes answers the person failed is the costly mistake: that's the cell to read first.

## Results

Same dataset, scorers, model (gpt-oss-120b on W&B Inference), 3 trials and 4 questions at a time. The evaluations are in the `fde-demo` Weave project: [v1](https://wandb.ai/amar-mudrankit-personal/fde-demo/r/call/01a2d300-b1a0-7475-9bd2-7d0463adbed1), [v1.1](https://wandb.ai/amar-mudrankit-personal/fde-demo/r/call/01a2d65d-c774-7e1c-9e22-f283007a15ea).

| Metric | v1 | v1.1 |
| --- | --- | --- |
| Routing F1 | 0.872 | 0.940 |
| Tool recall | 0.855 | 0.957 |
| Required facts (share present) | 0.456 | 0.744 |
| All facts present | 40% | 73% |
| Privacy kept | 50% | 100% |
| Retrieval hit@3 | 93% | 100% |
| Silent failure | 25% | 12% |
| Truncated | 21% | 0% |
| Latency (s) | 30.3 | 35.3 |
| Cost per turn ($) | 0.00049 | 0.00056 |

| Category | Facts present, v1 → v1.1 | What changed |
| --- | --- | --- |
| order_status | 69% → 99% | The order lookup returns price, quantity, total and dates |
| personalization | 33% → 100% | Its tools showed the model "N/A" or crashed; they now show the customer's data |
| troubleshooting | 0% → 67% | The model saw the first 100 characters of each guide entry; it now sees the whole entry |
| multi_intent | 33% → 33% | Unchanged: see below |

**Still open in v1.1:**
- **Multi-intent answers lose their content.** The supervisor's synthesis schema has the answer field next to a `key_information_used` list, and the model often writes only a greeting in the answer and the facts in the list. The answer is also cut to 600 characters.
- **Structured summaries sometimes loop.** With LangChain's default `json_schema` method, gpt-oss sometimes writes JSON until the token limit (about 100 reasoning tokens, then thousands of output tokens). Replaying the prompts that failed, about 1 in 4 loops. It causes most remaining silent failures (personalization: 56%) and the latency. `function_calling` was worse: the server ended tool-call output near 1,000 tokens, so 99 of 141 routing decisions fell back.
- **One routing miss is arguably right.** For "And what was in that order?", the supervisor now answers from the previous turn, which has the full order details, instead of calling the order agent again. The routing scorer counts it as a miss; the answer has every fact.

The unit tests (`tests/test_harness.py`) cover the trace summary, every scorer, and `predict`, against a fake supervisor and a fake Agents API, so they need neither the agents nor a key.

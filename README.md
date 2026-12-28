# PolicyPilot

> PolicyPilot answers employees' HR questions ("Can I carry over 8 leave days?") with a LangGraph agent. It reads company policy through RAG and checks live data through MCP tools, cites the clause it used, and hands off to a human when unsure. It ships with 30 golden test cases that run in CI on every push to `main` and on every LLM model change.

[![CI](https://github.com/Zenoharsh/policypilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Zenoharsh/policypilot/actions/workflows/ci.yml)
![Eval pass rate (Gemini)](https://img.shields.io/badge/evals%20gemini--3.5--flash--lite-90.0%25-brightgreen)
![Eval pass rate (qwen2.5:3b)](https://img.shields.io/badge/evals%20qwen2.5%3A3b-73.3%25-yellow)

The company, its policies and its employees are fictional ("Acme Semiconductors", offices in Bengaluru, Hyderabad and Chennai).

## Example

```text
$ python -m agent.graph "Can I take 3 days of earned leave next week?" --employee E1003 --model ollama
```

The agent classifies the question as `personal_balance`, retrieves the leave clauses, looks up
the earned-leave rules in the ontology, calls the `get_employee_profile` and `get_leave_balance`
MCP tools, sees that E1003 is still on probation, and says no. (With `qwen2.5:3b` it cites
LEAVE-3.2 instead of LEAVE-2.2: that is eval case g28, listed under Results.) An
out-of-scope request ("Can you approve my visa?") goes straight to the handoff node:
"I've passed this to HR ..." plus a summary for the HR team.

## Architecture

```mermaid
graph TD;
	__start__([start]) --> classify;
	classify -. out_of_scope .-> handoff;
	classify -. otherwise .-> retrieve;
	retrieve -. personal_balance / holiday .-> call_tools;
	retrieve -. policy .-> answer;
	call_tools --> answer;
	answer -. "confidence >= 0.6" .-> __end__([end]);
	answer -. "confidence < 0.6" .-> handoff;
	handoff --> __end__;
```

The agent talks to the HR system only through an MCP server over stdio (`langchain-mcp-adapters`), never by importing the client. Node-by-node details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Part | Where |
|---|---|
| LangGraph agent: 5 nodes, conditional edges | `agent/graph.py`, `agent/nodes.py`, `agent/state.py` |
| MCP tool wrappers with retries, auth and failure handling | `mcp_server/server.py`, `mcp_server/hr_client.py` |
| Fake HR API (bearer token, random 503s, slow responses) | `hr_api/app.py` |
| Ingestion, chunking, embeddings, Chroma | `rag/`, `experiments/chunking_embeddings.py` |
| OWL/RDF ontology + SPARQL helpers + validation | `ontology/leave.ttl`, `ontology/query.py` |
| Ontology vs RAG vs prompt decisions | [docs/DECISIONS.md](docs/DECISIONS.md) |
| Golden dataset, eval runner, failure triage, baseline | `evals/` |
| Unit and integration tests (no real LLM) | `tests/` |

## Results

All numbers below were measured on this repo; none are estimates.

### Golden evals (30 cases)

| Model | Pass rate | policy | personal balance | holiday | out of scope | tricky | Failures by cause |
|---|---|---|---|---|---|---|---|
| Ollama `qwen2.5:3b` (local, CPU) | **22/30 = 73.3%** | 7/12 | 8/8 | 3/4 | 3/3 | 1/3 | agent 8, tool 0, data 0 |
| Gemini `gemini-3.5-flash-lite` (in CI) | **27/30 = 90.0%** | 12/12 | 8/8 | 3/4 | 3/3 | 1/3 | agent 3, tool 0, data 0 |

Full reports: [Gemini](evals/reports/gemini.md), [Ollama](evals/reports/ollama.md). The fake HR API ran with `FAILURE_RATE=0.2` in both runs, and no failure was caused by a tool.

The 3 Gemini failures (all **agent**):

- g28: right answer (no earned leave during probation) but no clause cited.
- g30: "Can I carry over all of my earned leave balance?" was routed as a general policy question, so the agent never looked up the employee's 11 days. The Ollama run fails the same way, which points at the classifier prompt rather than the model.
- g21: correct answer (1 November is a holiday in Bengaluru) that did not name the holiday, which the case requires. Arguably the case is too strict; it is left as is rather than loosened to raise the score.

The 8 Ollama failures (also all **agent**):

- 4 policy questions (hotel limit, per diem, stolen laptop, vendor gift) were classified `out_of_scope` by the 3B model and handed off. Retrieval was not the problem: the experiment below finds those clauses in the top 3.
- 2 routing mistakes between `policy` and `personal_balance`. In g03 the model also misread "more than 2 days" and said no certificate is needed for 3 days; the case only checked for the word "certificate", so it now requires "yes" (a weak check found by reading the failure). g30 also left out the employee's 11-day balance.
- 1 answer listed only part of the Hyderabad holidays (g22).
- 1 answer gave the right "no" for a probation employee but cited the wrong clause (g28).

The Ollama evals run locally (Ollama inside GitHub Actions is slow); the report is committed. CI runs the Gemini evals.

### Chunking x embedding experiment (recall@3 on 20 questions)

| Chunking | Embedding | Chunks | Recall@3 | MRR@3 |
|---|---|---|---|---|
| fixed-500 (50 overlap) | all-MiniLM-L6-v2 | 33 | 0.95 | 0.83 |
| fixed-500 (50 overlap) | **bge-small-en-v1.5** | 33 | **0.95** | **0.84** |
| by-section | all-MiniLM-L6-v2 | 57 | 0.85 | 0.75 |
| by-section | bge-small-en-v1.5 | 57 | 0.85 | 0.85 |

**Winner: fixed-500 + bge-small**: best recall@3 and the best MRR at that recall. Caveat: a 500-character window often spans two clauses and counts as a hit for either, which favours fixed chunks; to keep citations exact, every chunk carries all the clause IDs it covers and the agent drops any citation that is not in its context. Reproduce with `python -m experiments.chunking_embeddings` (writes `experiments/results.json`).

## How the MCP tools handle failure

- **Retries**: 503/502/504, timeouts (2 s) and connection errors are retried with exponential backoff (0.5 s, 1 s, 2 s), then reported as `unavailable`.
- **No pointless retries**: 401/403 raise `HRAuthError` and 404 raises `EmployeeNotFound` immediately.
- **Auth**: the bearer token comes from `HR_API_TOKEN`; only the HR variables are passed to the MCP server process, so LLM keys never reach it.
- **Errors as data**: every tool returns `{"error": "...", "message": "..."}` instead of a stack trace, e.g. `not_found` -> "Ask the user to check their employee ID", which the model passes on.
- **Fail safe**: auth or transport failures cap the answer's confidence, so the graph hands off to HR.

## The decisions log

[docs/DECISIONS.md](docs/DECISIONS.md) records, fact by fact, whether it lives in the ontology, the RAG index, the prompt or a tool, and why.

## Run it

Python 3.11+.

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
cp .env.example .env && set -a && . ./.env && set +a      # then set GEMINI_API_KEY, or use Ollama
uvicorn hr_api.app:app --port 8001 &                      # the fake HR API
python -m evals.run_evals --model gemini                  # or: python -m agent.graph "..." --employee E1004
```

`ollama pull qwen2.5:3b` first to use `--model ollama`. On a machine without a GPU, install the CPU build of PyTorch first (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) to keep the install small. The vector index is built on first use (or with `python -m rag.ingest`).

Checks: `ruff check . && ruff format --check . && mypy && pytest` (the embedding test downloads `bge-small` on first run; skip it with `pytest -m "not embeddings"`).

The fake company lives on **14 June 2027** (`as_of` in `data/employees.json`) so probation status and balances stay stable whenever you run it; override with `ACME_TODAY`.

## CI

`.github/workflows/ci.yml`:

- **checks** (every PR and push): `ruff`, `ruff format --check`, `mypy --strict`, `pytest` (102 tests, including an end-to-end MCP-over-stdio test against a live fake HR API).
- **evals** (push to `main`, or manual run with a `model` input): starts the fake HR API with 20% failures, runs the golden set, uploads `report.md`, writes it to the job summary, and fails if the pass rate drops more than 5 points below `evals/baseline.json`. Add a `GEMINI_API_KEY` repository secret to enable it; accept a new baseline with `python -m evals.run_evals --model gemini --update-baseline` and commit `evals/baseline.json`. The report flags when the model behind a name changed since the baseline. If the LLM provider itself fails (quota, outage), the run stops and is reported as invalid instead of being scored, because a case the model never saw says nothing about the agent.

## What I'd do next

- More golden cases, and an LLM-as-judge score for answer quality on top of the exact checks.
- Fix the classifier failures above (few-shot examples for travel/IT/conduct questions) and show the before/after in the report.
- Temporal for long-running HR workflows (leave approval, exit checklists).

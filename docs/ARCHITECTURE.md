# Architecture

PolicyPilot is a LangGraph state machine. Each node is a typed async function that takes the
`AgentState` and returns only the keys it changes.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	classify(classify)
	retrieve(retrieve)
	call_tools(call_tools)
	answer(answer)
	handoff(handoff)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify;
	answer -. &nbsp;done&nbsp; .-> __end__;
	answer -.-> handoff;
	call_tools --> answer;
	classify -.-> handoff;
	classify -.-> retrieve;
	retrieve -.-> answer;
	retrieve -.-> call_tools;
	handoff --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

(Generated with `python -m agent.graph --mermaid`.)

## Components

```
employee question
      |
      v
 LangGraph agent (agent/) --stdio MCP--> mcp_server/server.py --HTTP+Bearer--> hr_api/app.py
      |   |                                 (retries, timeouts,          (fake HR system,
      |   |                                  errors as data)              20% 503s, slow calls)
      |   +--> rag/retriever.py  (Chroma + bge-small embeddings over data/policies)
      +------> ontology/query.py (rdflib + SPARQL over ontology/leave.ttl)
```

## Nodes

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `classify` | LLM with structured output (`Classification`) picks the intent and extracts city/year. If the output cannot be parsed, a keyword fallback decides and `classify_fallback` is set so the eval report shows it. | question, employee_id | intent, city, year |
| `retrieve` | Vector search for the top 4 policy chunks (each keeps its clause IDs) and an ontology lookup for the leave types the question mentions. | question, intent | retrieved, rules |
| `call_tools` | Only for `personal_balance` and `holiday`. Calls the MCP tools `get_employee_profile`, `get_leave_balance`, `get_holidays`. Combines the profile with the ontology to compute eligibility (e.g. earned leave is blocked during probation). | intent, employee_id, city, year, rules | tool_results, rules.eligibility |
| `answer` | LLM with structured output (`DraftAnswer`: answer, citations, confidence) over a context of clauses, rules and live HR data. Citations not present in the context are dropped. A policy answer with no valid citation is capped at confidence 0.5; an auth or transport failure from a tool is capped at 0.3. | everything above | answer, citations, confidence |
| `handoff` | Returns "I've passed this to HR" plus a summary for the HR team (who asked, what, why it was handed off). | question, intent, handoff_reason | answer, handoff |

## Edges

- `classify` -> `handoff` when the intent is `out_of_scope`, otherwise -> `retrieve`.
- `retrieve` -> `call_tools` for `personal_balance` / `holiday`, otherwise -> `answer`.
- `answer` -> END when confidence >= 0.6, otherwise -> `handoff`.

## Why a graph and not a loop

The workflow has fixed phases with clear entry conditions. A graph makes each phase a unit
that can be tested alone (`tests/test_graph_routing.py` drives it with a scripted LLM), makes
the routing decisions explicit and auditable, and stops a small model from wandering: the LLM
decides *what the question is* and *how to phrase the answer*, while code decides which tools
run. A free-form ReAct loop would let a 3B model call tools in the wrong order or not at all.

## How a tool error flows back to the model

1. The HR API returns 503 / times out -> `HRClient` retries with backoff (0.5 s, 1 s, 2 s).
2. Still failing -> `HRUnavailable` -> the MCP tool returns
   `{"error": "unavailable", "message": "... Tell the user to try again later."}`.
3. `call_tools` stores it in `tool_results`; `answer` shows it to the LLM under
   LIVE HR DATA with the rule "pass on what the message tells the employee to do".
4. Auth failures (`auth_error`) are not something the employee can fix, so the answer node
   caps confidence and the graph hands off to HR.

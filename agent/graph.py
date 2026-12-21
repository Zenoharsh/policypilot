"""LangGraph wiring: 5 nodes, conditional edges after classify, retrieve and answer.

    START -> classify -(out_of_scope)-> handoff -> END
                      -(otherwise)----> retrieve -(balance/holiday)-> call_tools -> answer
                                                 -(policy)---------------------> answer
    answer -(confidence >= 0.6)-> END
           -(confidence <  0.6)-> handoff -> END

CLI:  python -m agent.graph "How many earned leave days can I carry over?" --model gemini
      python -m agent.graph --mermaid
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any, cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.nodes import (
    Deps,
    confident_enough,
    make_answer,
    make_call_tools,
    make_classify,
    make_handoff,
    make_retrieve,
    needs_tools,
    route_after_classify,
)
from agent.state import AgentState


def build_graph(deps: Deps) -> CompiledStateGraph[AgentState, Any, AgentState, AgentState]:
    g = StateGraph(AgentState)
    g.add_node("classify", make_classify(deps))
    g.add_node("retrieve", make_retrieve(deps))
    g.add_node("call_tools", make_call_tools(deps))
    g.add_node("answer", make_answer(deps))
    g.add_node("handoff", make_handoff(deps))

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify", route_after_classify, {"retrieve": "retrieve", "handoff": "handoff"}
    )
    g.add_conditional_edges(
        "retrieve", needs_tools, {"call_tools": "call_tools", "answer": "answer"}
    )
    g.add_edge("call_tools", "answer")
    g.add_conditional_edges("answer", confident_enough, {"done": END, "handoff": "handoff"})
    g.add_edge("handoff", END)
    return g.compile()


def mermaid() -> str:
    """The graph diagram. Building the graph does not call any dependency."""
    deps = Deps(llm=None, retriever=None, tools=None)  # type: ignore[arg-type]
    return build_graph(deps).get_graph().draw_mermaid()


async def ask(question: str, employee_id: str | None, model: str) -> AgentState:
    from agent.llm import get_llm
    from agent.tools import mcp_tool_caller
    from rag.retriever import open_retriever

    retriever = open_retriever()
    async with mcp_tool_caller() as tools:
        app = build_graph(Deps(llm=get_llm(model), retriever=retriever, tools=tools))
        state: AgentState = {"question": question, "employee_id": employee_id}
        return cast(AgentState, await app.ainvoke(state))


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask PolicyPilot a question.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--employee", default=None, help="employee ID, e.g. E1004")
    parser.add_argument("--model", default="gemini", choices=["gemini", "ollama"])
    parser.add_argument("--mermaid", action="store_true", help="print the graph diagram")
    parser.add_argument("--json", action="store_true", help="print the full final state")
    args = parser.parse_args()
    if args.mermaid:
        print(mermaid())
        return
    if not args.question:
        parser.error("question is required unless --mermaid is given")
    result = asyncio.run(ask(args.question, args.employee, args.model))
    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return
    print(result.get("answer", ""))
    if result.get("citations"):
        print(f"\nCitations: {', '.join(result['citations'])}")
    print(
        f"Intent: {result.get('intent')}  Confidence: {result.get('confidence', 0):.2f}  "
        f"Handoff: {result.get('handoff', False)}"
    )


if __name__ == "__main__":
    main()

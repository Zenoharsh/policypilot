"""The state that flows through the LangGraph agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

Intent = Literal["policy", "personal_balance", "holiday", "out_of_scope"]
INTENTS: tuple[Intent, ...] = ("policy", "personal_balance", "holiday", "out_of_scope")


class AgentState(TypedDict, total=False):
    # input
    question: str
    employee_id: str | None
    # classify
    intent: Intent
    city: str | None
    year: int | None
    classify_fallback: bool  # True if the LLM output could not be used and keywords decided
    llm_error: str  # set when the provider itself failed (quota, outage), not the model's output
    # retrieve
    retrieved: list[dict[str, Any]]  # chunks with clause_id
    rules: dict[str, Any]  # facts from the ontology
    # call_tools
    tool_results: list[dict[str, Any]]  # {"tool", "args", "result"}
    # answer / handoff
    answer: str
    citations: list[str]
    confidence: float
    handoff: bool
    handoff_reason: str | None

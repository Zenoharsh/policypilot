"""Graph nodes. Each node is a typed async function ``(state) -> partial state``.

Nodes get their dependencies (LLM, retriever, MCP tools) from :class:`Deps`, so tests can
swap in fakes without touching the graph wiring.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agent.schemas import Classification, DraftAnswer
from agent.state import INTENTS, AgentState, Intent
from agent.tools import ToolCaller
from common.settings import SUPPORTED_CITIES, company_today
from ontology.query import LEAVE_TYPES, is_eligible, leave_rule

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.6
CLAUSE_ID = re.compile(r"\b[A-Z]+-\d+\.\d+\b")
HARD_TOOL_ERRORS = frozenset({"auth_error", "tool_failed", "hr_error"})

M = TypeVar("M", bound=BaseModel)


class StructuredLLM(Protocol):
    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any: ...


class Searcher(Protocol):
    def search(self, query: str, k: int = 4) -> Sequence[Any]: ...


@dataclass
class Deps:
    llm: StructuredLLM
    retriever: Searcher
    tools: ToolCaller
    top_k: int = 4


class Node(Protocol):
    """A graph node: takes the state, returns the keys it changes."""

    def __call__(self, state: AgentState) -> Awaitable[AgentState]: ...


class LLMCallError(Exception):
    """The LLM provider failed (quota, outage, bad key), so the model never answered."""


async def structured_call(llm: StructuredLLM, schema: type[M], messages: list[Any]) -> M:
    """Ask the LLM for ``schema``.

    Raises ValueError if the output does not validate and LLMCallError if the provider failed,
    so callers (and the evals) can tell a wrong model from an unreachable one.
    """
    runnable = llm.with_structured_output(schema)
    try:
        raw = await runnable.ainvoke(messages)
    except ValueError:  # includes LangChain's OutputParserException
        raise
    except Exception as exc:
        raise LLMCallError(f"{type(exc).__name__}: {exc}") from exc
    if isinstance(raw, schema):
        return raw
    if raw is None:
        raise ValueError("LLM returned no structured output")
    try:
        return schema.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc


# ---------------------------------------------------------------- classify

CLASSIFY_SYSTEM = """You route questions sent to the HR helpdesk of Acme Semiconductors \
(offices in Bengaluru, Hyderabad and Chennai).

Pick exactly one intent:
- policy: a general question about company rules: leave rules, carry-over, encashment, \
work from home, travel and expenses, notice period, parental leave, laptops and IT, code of \
conduct, how holidays work.
- personal_balance: about the asker's OWN leave balance ("how many sick days do I have \
left?") or whether THEY personally can take a kind of leave right now.
- holiday: which dates are public holidays, or whether a date is a holiday, for an office.
- out_of_scope: not an HR policy question (weather, coding help, jokes), or a request to DO \
something (approve, book, apply, cancel, change salary, process a visa). PolicyPilot only \
answers questions; it cannot take actions.

Also extract the office city and the year if the question names them; otherwise null."""

OUT_OF_SCOPE_HINTS = re.compile(
    r"\b(approve|cancel|visa|passport|salary hike|promot|weather|joke"
    r"|book (a|my|me)|apply for me|submit for me|change my salary)\w*",
    re.IGNORECASE,
)
HOLIDAY_HINTS = re.compile(r"\b(holiday|festival|diwali|deepavali|pongal|christmas|ugadi)\w*", re.I)
PERSONAL_HINTS = re.compile(r"\b(balance|left|remaining|do i have|can i take|my leave)\b", re.I)


def keyword_classify(question: str, employee_id: str | None) -> Intent:
    """Fallback used only when the LLM's structured output cannot be parsed."""
    if OUT_OF_SCOPE_HINTS.search(question):
        return "out_of_scope"
    if HOLIDAY_HINTS.search(question) and not re.search(r"\b(work|compensat)", question, re.I):
        return "holiday"
    if employee_id and PERSONAL_HINTS.search(question):
        return "personal_balance"
    return "policy"


def normalise_city(city: str | None) -> str | None:
    if not city:
        return None
    lookup = {c.lower(): c for c in SUPPORTED_CITIES}
    lookup.update({"bangalore": "Bengaluru", "madras": "Chennai"})
    return lookup.get(city.strip().lower(), city.strip())


def make_classify(deps: Deps) -> Node:
    async def classify(state: AgentState) -> AgentState:
        question = state["question"]
        employee_id = state.get("employee_id")
        messages = [
            SystemMessage(CLASSIFY_SYSTEM),
            HumanMessage(
                f"Today is {company_today().isoformat()}.\n"
                f"Question: {question}\n"
                f"(The asker {'is' if employee_id else 'is not'} logged in with an employee ID.)"
            ),
        ]
        try:
            result = await structured_call(deps.llm, Classification, messages)
            if result.intent not in INTENTS:
                raise ValueError(f"unknown intent {result.intent}")
            return {
                "intent": result.intent,
                "city": normalise_city(result.city),
                "year": result.year,
                "classify_fallback": False,
            }
        except Exception as exc:  # broken JSON, provider error, ...
            logger.warning("classify: LLM output unusable (%s); using keyword fallback", exc)
            fallback: AgentState = {
                "intent": keyword_classify(question, employee_id),
                "city": next((c for c in SUPPORTED_CITIES if c.lower() in question.lower()), None),
                "year": None,
                "classify_fallback": True,
            }
            if isinstance(exc, LLMCallError):
                fallback["llm_error"] = str(exc)
            return fallback

    return classify


# ---------------------------------------------------------------- retrieve

LEAVE_TYPE_PATTERNS: dict[str, re.Pattern[str]] = {
    "EarnedLeave": re.compile(r"\b(earned|EL|privilege|PL|annual leave|vacation)\b", re.I),
    "SickLeave": re.compile(r"\b(sick|medical|unwell|ill)\b", re.I),
    "CasualLeave": re.compile(r"\b(casual|CL)\b", re.I),
    "ParentalLeave": re.compile(
        r"\b(parental|maternity|paternity|adoption|adopt\w*|new (father|mother|parent)|baby)\b",
        re.I,
    ),
}
EARNED_ONLY_TOPICS = re.compile(r"carry|roll(s|ed)? over|encash|lapse", re.I)


def detect_leave_types(question: str, intent: Intent | None) -> list[str]:
    found = [lt for lt, pattern in LEAVE_TYPE_PATTERNS.items() if pattern.search(question)]
    if not found and EARNED_ONLY_TOPICS.search(question):
        found = ["EarnedLeave"]
    if not found and intent == "personal_balance":
        found = ["EarnedLeave", "SickLeave", "CasualLeave"]
    return [lt for lt in LEAVE_TYPES if lt in found]


def make_retrieve(deps: Deps) -> Node:
    async def retrieve(state: AgentState) -> AgentState:
        question = state["question"]
        hits = await asyncio.to_thread(deps.retriever.search, question, deps.top_k)
        leave_types = detect_leave_types(question, state.get("intent"))
        rules = {"leave_types": {lt: asdict(leave_rule(lt)) for lt in leave_types}}
        return {"retrieved": [h.as_dict() for h in hits], "rules": rules}

    return retrieve


# ---------------------------------------------------------------- call_tools


def make_call_tools(deps: Deps) -> Node:
    async def call_tools(state: AgentState) -> AgentState:
        intent = state.get("intent")
        employee_id = state.get("employee_id")
        results: list[dict[str, Any]] = []
        rules = dict(state.get("rules") or {})

        async def call(tool: str, args: dict[str, Any]) -> dict[str, Any]:
            result = await deps.tools.call(tool, args)
            results.append({"tool": tool, "args": args, "result": result})
            return result

        profile: dict[str, Any] | None = None
        if employee_id:
            profile = await call("get_employee_profile", {"employee_id": employee_id})
            if "error" in profile:
                profile = None

        if intent == "personal_balance":
            if not employee_id:
                results.append(
                    {
                        "tool": "get_leave_balance",
                        "args": {},
                        "result": {
                            "error": "missing_employee_id",
                            "message": "Ask the employee to log in or give their employee ID "
                            "(like E1004).",
                        },
                    }
                )
            else:
                await call("get_leave_balance", {"employee_id": employee_id})
                if profile is not None:
                    leave_types = list(rules.get("leave_types", {}))
                    rules["eligibility"] = {
                        "employee_grade": profile["grade"],
                        "on_probation": profile["on_probation"],
                        "probation_ends_on": profile["probation_ends_on"],
                        "can_take_now": {
                            lt: is_eligible(lt, profile["grade"], profile["on_probation"])
                            for lt in leave_types
                        },
                    }
        elif intent == "holiday":
            city = state.get("city") or (profile or {}).get("city")
            year = state.get("year") or company_today().year
            if not city:
                results.append(
                    {
                        "tool": "get_holidays",
                        "args": {"year": year},
                        "result": {
                            "error": "missing_city",
                            "message": "Ask which office city: Bengaluru, Hyderabad or Chennai.",
                        },
                    }
                )
            else:
                await call("get_holidays", {"city": city, "year": year})

        return {"tool_results": results, "rules": rules}

    return call_tools


# ---------------------------------------------------------------- answer

ANSWER_SYSTEM = """You are PolicyPilot, the HR helpdesk assistant of Acme Semiconductors.
Answer the employee's question using ONLY the CONTEXT.

Rules:
1. Every fact and number must come from the CONTEXT. Never guess a number. Write numbers \
exactly as they appear (for example 17.5 days, Rs 6,000).
2. Cite the clause IDs you relied on, like [LEAVE-3.2], in the answer text, and list them \
in "citations". Only cite clause IDs that appear in the CONTEXT. Live HR data needs no citation.
3. If ELIGIBILITY says the employee cannot take a leave type now, say so clearly and cite the \
clause that explains why.
4. If a LIVE HR DATA entry contains an "error", do not invent data: pass on what its \
"message" tells the employee to do.
5. Answer in 1 to 4 sentences, addressed to the employee ("you").
6. confidence: 0.9 or more when the CONTEXT directly answers the question; 0.6 to 0.8 when \
it answers only part; below 0.6 when the CONTEXT does not contain the answer."""


def _tidy_numbers(value: Any) -> Any:
    """Show 14.0 as 14 so the model copies numbers the way people write them."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _tidy_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_tidy_numbers(v) for v in value]
    return value


def build_context(state: AgentState) -> str:
    parts = [f"TODAY: {company_today().isoformat()}"]
    chunks = state.get("retrieved") or []
    if chunks:
        parts.append("POLICY CLAUSES:")
        for c in chunks:
            body = c["text"].strip()
            ids = ", ".join(c.get("clause_ids") or [c["clause_id"]])
            parts.append(f"[{ids}] (from {c['source']})\n{body}")
    rules = state.get("rules") or {}
    if rules.get("leave_types"):
        parts.append("LEAVE RULES (from the ontology; each lists its source clauses):")
        parts.append(json.dumps(_tidy_numbers(rules["leave_types"]), indent=1))
    if rules.get("eligibility"):
        parts.append("ELIGIBILITY (computed for this employee from the leave rules):")
        parts.append(json.dumps(_tidy_numbers(rules["eligibility"]), indent=1))
    tool_results = state.get("tool_results") or []
    if tool_results:
        parts.append("LIVE HR DATA (from HR system tools):")
        for t in tool_results:
            parts.append(
                f"{t['tool']}({json.dumps(t['args'])}) -> {json.dumps(_tidy_numbers(t['result']))}"
            )
    return "\n\n".join(parts)


def context_clause_ids(state: AgentState) -> set[str]:
    ids: set[str] = set()
    for c in state.get("retrieved") or []:
        ids.update(c.get("clause_ids") or [c["clause_id"]])
    for rule in (state.get("rules") or {}).get("leave_types", {}).values():
        ids.update(rule.get("clauses", []))
    return ids


def make_answer(deps: Deps) -> Node:
    async def answer(state: AgentState) -> AgentState:
        messages = [
            SystemMessage(ANSWER_SYSTEM),
            HumanMessage(
                f"CONTEXT\n=======\n{build_context(state)}\n\n"
                f"Employee ID: {state.get('employee_id') or 'not given'}\n"
                f"Question: {state['question']}"
            ),
        ]
        try:
            draft = await structured_call(deps.llm, DraftAnswer, messages)
        except Exception as exc:
            logger.warning("answer: LLM output unusable (%s)", exc)
            failed: AgentState = {
                "answer": "",
                "citations": [],
                "confidence": 0.0,
                "handoff_reason": "the model did not return a usable answer",
            }
            if isinstance(exc, LLMCallError):
                failed["llm_error"] = str(exc)
                failed["handoff_reason"] = "the language model was unavailable"
            return failed

        allowed = context_clause_ids(state)
        cited = [c.strip().strip("[]").upper() for c in draft.citations]
        cited += CLAUSE_ID.findall(draft.answer)
        citations = sorted({c for c in cited if c in allowed})

        confidence = float(draft.confidence)
        reason: str | None = None
        if state.get("intent") == "policy" and not citations:
            confidence = min(confidence, 0.5)
            reason = "no policy clause supports the answer"
        hard_errors = [
            t["result"]["error"]
            for t in state.get("tool_results") or []
            if t["result"].get("error") in HARD_TOOL_ERRORS
        ]
        if hard_errors:
            confidence = min(confidence, 0.3)
            reason = f"HR tool failure ({', '.join(hard_errors)})"
        if confidence < CONFIDENCE_THRESHOLD and reason is None:
            reason = f"low confidence ({confidence:.2f})"
        return {
            "answer": draft.answer.strip(),
            "citations": citations,
            "confidence": confidence,
            "handoff_reason": reason,
        }

    return answer


# ---------------------------------------------------------------- handoff

HANDOFF_PREFIX = "I've passed this to HR"


def make_handoff(deps: Deps) -> Node:
    async def handoff(state: AgentState) -> AgentState:
        intent = state.get("intent")
        if intent == "out_of_scope":
            reason = "outside what PolicyPilot can answer"
            lead = (
                f"{HANDOFF_PREFIX}: that is outside what I can help with, "
                "so someone from the HR team will follow up with you."
            )
        else:
            reason = state.get("handoff_reason") or "low confidence"
            lead = (
                f"{HANDOFF_PREFIX}: I could not answer this reliably from the policies, "
                "so someone from the HR team will follow up with you."
            )
        summary = (
            f"Summary for HR: employee {state.get('employee_id') or '(not logged in)'} asked "
            f'"{state["question"]}" (intent: {intent}; reason: {reason}).'
        )
        return {
            "answer": f"{lead}\n\n{summary}",
            "handoff": True,
            "handoff_reason": reason,
            "confidence": state.get("confidence", 0.0),
            "citations": state.get("citations", []),
        }

    return handoff


# ---------------------------------------------------------------- routing


def route_after_classify(state: AgentState) -> str:
    return "handoff" if state.get("intent") == "out_of_scope" else "retrieve"


def needs_tools(state: AgentState) -> str:
    return "call_tools" if state.get("intent") in ("personal_balance", "holiday") else "answer"


def confident_enough(state: AgentState) -> str:
    return "done" if state.get("confidence", 0.0) >= CONFIDENCE_THRESHOLD else "handoff"

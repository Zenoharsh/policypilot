"""Graph routing and node behaviour with a scripted LLM (no real model calls)."""

from __future__ import annotations

from typing import Any, cast

import pytest

from agent.graph import build_graph, mermaid
from agent.nodes import (
    Deps,
    confident_enough,
    detect_leave_types,
    keyword_classify,
    needs_tools,
    route_after_classify,
)
from agent.schemas import Classification, DraftAnswer
from agent.state import AgentState
from tests.fakes import FakeLLM, FakeRetriever, FakeTools, chunk

PROFILE_ON_PROBATION = {
    "employee_id": "E1003",
    "name": "Meena Iyer",
    "city": "Chennai",
    "grade": "G2",
    "joined_on": "2027-02-15",
    "probation_ends_on": "2027-08-15",
    "on_probation": True,
    "as_of": "2027-06-14",
}
BALANCE = {"employee_id": "E1003", "earned": 4.5, "sick": 10.0, "casual": 5.5}


async def run(
    llm: FakeLLM,
    question: str,
    employee_id: str | None = None,
    retriever: FakeRetriever | None = None,
    tools: FakeTools | None = None,
) -> tuple[AgentState, FakeTools]:
    tools = tools or FakeTools()
    deps = Deps(llm=llm, retriever=retriever or FakeRetriever([chunk("LEAVE-3.2")]), tools=tools)
    state: AgentState = {"question": question, "employee_id": employee_id}
    return cast(AgentState, await build_graph(deps).ainvoke(state)), tools


# ------------------------------------------------------------ pure routing functions


@pytest.mark.parametrize(
    ("intent", "route"),
    [
        ("out_of_scope", "handoff"),
        ("policy", "retrieve"),
        ("personal_balance", "retrieve"),
        ("holiday", "retrieve"),
    ],
)
def test_route_after_classify(intent: Any, route: str) -> None:
    assert route_after_classify({"intent": intent}) == route


@pytest.mark.parametrize(
    ("intent", "route"),
    [
        ("policy", "answer"),
        ("personal_balance", "call_tools"),
        ("holiday", "call_tools"),
    ],
)
def test_needs_tools(intent: Any, route: str) -> None:
    assert needs_tools({"intent": intent}) == route


def test_confident_enough_threshold() -> None:
    assert confident_enough({"confidence": 0.6}) == "done"
    assert confident_enough({"confidence": 0.59}) == "handoff"
    assert confident_enough({}) == "handoff"


# ------------------------------------------------------------ whole graph


async def test_out_of_scope_goes_straight_to_handoff() -> None:
    llm = FakeLLM(Classification(intent="out_of_scope"))
    retriever = FakeRetriever()
    state, tools = await run(llm, "Can you approve my visa?", "E1002", retriever=retriever)
    assert state["handoff"] is True
    assert state["answer"].startswith("I've passed this to HR")
    assert "Can you approve my visa?" in state["answer"]  # summary for HR
    assert retriever.queries == [] and tools.calls == []  # nothing else ran
    assert [name for name, _ in llm.calls] == ["Classification"]


async def test_policy_question_answers_with_citation_and_no_tools() -> None:
    llm = FakeLLM(
        Classification(intent="policy"),
        DraftAnswer(
            answer="You can carry over up to 10 days [LEAVE-3.2].",
            citations=["LEAVE-3.2"],
            confidence=0.95,
        ),
    )
    state, tools = await run(llm, "How many earned leave days can I carry over?")
    assert state["citations"] == ["LEAVE-3.2"]
    assert state.get("handoff", False) is False
    assert tools.calls == []
    context = llm.prompt_text("DraftAnswer")
    assert "[LEAVE-3.2]" in context and '"max_carry_over": 10' in context


async def test_citations_not_in_context_are_dropped_and_policy_without_citation_hands_off() -> None:
    llm = FakeLLM(
        Classification(intent="policy"),
        DraftAnswer(answer="It is 12 days.", citations=["LEAVE-9.9"], confidence=0.9),
    )
    state, _ = await run(
        llm, "What is the WFH internet allowance?", retriever=FakeRetriever([chunk("WFH-3.1")])
    )
    assert state["handoff"] is True
    assert state["handoff_reason"] == "no policy clause supports the answer"


async def test_low_confidence_answer_hands_off() -> None:
    llm = FakeLLM(
        Classification(intent="policy"),
        DraftAnswer(answer="Maybe [LEAVE-3.2].", citations=["LEAVE-3.2"], confidence=0.3),
    )
    state, _ = await run(llm, "Can I carry over leave?")
    assert state["handoff"] is True
    assert "low confidence" in (state["handoff_reason"] or "")


async def test_personal_balance_calls_tools_and_computes_eligibility() -> None:
    llm = FakeLLM(
        Classification(intent="personal_balance"),
        DraftAnswer(
            answer="You are on probation, so you cannot take earned leave [LEAVE-2.2].",
            citations=["LEAVE-2.2"],
            confidence=0.9,
        ),
    )
    tools = FakeTools({"get_employee_profile": PROFILE_ON_PROBATION, "get_leave_balance": BALANCE})
    state, _ = await run(
        llm,
        "Can I take 3 days of earned leave next week?",
        "E1003",
        retriever=FakeRetriever([chunk("LEAVE-2.2")]),
        tools=tools,
    )
    assert [name for name, _ in tools.calls] == ["get_employee_profile", "get_leave_balance"]
    assert state["rules"]["eligibility"]["can_take_now"] == {"EarnedLeave": False}
    assert state["citations"] == ["LEAVE-2.2"] and state.get("handoff", False) is False
    context = llm.prompt_text("DraftAnswer")
    assert '"earned": 4.5' in context and '"sick": 10' in context  # 10.0 shown as 10


async def test_personal_balance_without_employee_id_asks_for_it() -> None:
    llm = FakeLLM(
        Classification(intent="personal_balance"),
        DraftAnswer(answer="Please give your employee ID.", confidence=0.9),
    )
    state, tools = await run(llm, "What's my sick leave balance?", None)
    assert tools.calls == []
    assert state["tool_results"][0]["result"]["error"] == "missing_employee_id"
    assert "missing_employee_id" in llm.prompt_text("DraftAnswer")


async def test_not_found_tool_error_reaches_the_model_without_handoff() -> None:
    not_found = {
        "error": "not_found",
        "message": "No employee with id E9999. Ask the user to check their employee ID.",
    }
    llm = FakeLLM(
        Classification(intent="personal_balance"),
        DraftAnswer(answer="Please check your employee ID.", confidence=0.9),
    )
    tools = FakeTools({"get_employee_profile": not_found, "get_leave_balance": not_found})
    state, _ = await run(llm, "What's my sick leave balance?", "E9999", tools=tools)
    assert state.get("handoff", False) is False
    assert "check their employee ID" in llm.prompt_text("DraftAnswer")


async def test_auth_failure_from_tools_hands_off() -> None:
    auth = {"error": "auth_error", "message": "PolicyPilot could not authenticate."}
    llm = FakeLLM(
        Classification(intent="personal_balance"),
        DraftAnswer(answer="Something went wrong.", confidence=0.9),
    )
    tools = FakeTools({"get_employee_profile": auth, "get_leave_balance": auth})
    state, _ = await run(llm, "What's my leave balance?", "E1001", tools=tools)
    assert state["handoff"] is True and "auth_error" in (state["handoff_reason"] or "")


async def test_holiday_uses_profile_city_and_company_year() -> None:
    llm = FakeLLM(
        Classification(intent="holiday", city=None, year=None),
        DraftAnswer(answer="Pongal is on 14 January 2027.", confidence=0.9),
    )
    tools = FakeTools(
        {
            "get_employee_profile": {**PROFILE_ON_PROBATION, "city": "Chennai"},
            "get_holidays": {"city": "Chennai", "year": 2027, "holidays": []},
        }
    )
    await run(llm, "When is Pongal this year?", "E1009", tools=tools)
    assert ("get_holidays", {"city": "Chennai", "year": 2027}) in tools.calls


async def test_holiday_city_from_question_is_normalised() -> None:
    llm = FakeLLM(
        Classification(intent="holiday", city="bangalore", year=2027),
        DraftAnswer(answer="Yes.", confidence=0.9),
    )
    tools = FakeTools({"get_holidays": {"city": "Bengaluru", "year": 2027, "holidays": []}})
    await run(llm, "Holidays in Bangalore 2027?", None, tools=tools)
    assert tools.calls == [("get_holidays", {"city": "Bengaluru", "year": 2027})]


async def test_unparseable_classification_falls_back_to_keywords() -> None:
    llm = FakeLLM(ValueError("model returned prose instead of JSON"))
    state, _ = await run(llm, "Can you approve my visa?", "E1002")
    assert state["classify_fallback"] is True
    assert state["intent"] == "out_of_scope" and state["handoff"] is True


async def test_unusable_answer_hands_off() -> None:
    llm = FakeLLM(Classification(intent="policy"), ValueError("bad json"))
    state, _ = await run(llm, "How many earned leave days can I carry over?")
    assert state["handoff"] is True
    assert state["handoff_reason"] == "the model did not return a usable answer"


async def test_provider_outage_is_recorded_and_hands_off() -> None:
    down = ConnectionError("503 from provider")
    state, _ = await run(FakeLLM(down, down), "How many earned leave days can I carry over?")
    assert "503 from provider" in state["llm_error"]
    assert state["handoff"] is True
    assert state["handoff_reason"] == "the language model was unavailable"


async def test_bad_model_output_is_not_a_provider_error() -> None:
    state, _ = await run(FakeLLM(ValueError("not json"), ValueError("not json")), "Carry over?")
    assert "llm_error" not in state


async def test_dict_structured_output_is_validated() -> None:
    llm = FakeLLM(
        {"intent": "policy"},
        {"answer": "Up to 10 days [LEAVE-3.2].", "citations": [], "confidence": 0.8},
    )
    state, _ = await run(llm, "How much earned leave carries over?")
    assert state["citations"] == ["LEAVE-3.2"]  # picked up from the answer text


# ------------------------------------------------------------ helpers


def test_detect_leave_types() -> None:
    assert detect_leave_types("How many sick days do I have?", "personal_balance") == ["SickLeave"]
    assert detect_leave_types("Can I carry over leave?", "policy") == ["EarnedLeave"]
    assert detect_leave_types("What is my balance?", "personal_balance") == [
        "EarnedLeave",
        "SickLeave",
        "CasualLeave",
    ]
    assert detect_leave_types("How long is maternity leave?", "policy") == ["ParentalLeave"]
    assert detect_leave_types("What is the hotel limit?", "policy") == []


@pytest.mark.parametrize(
    ("question", "employee_id", "intent"),
    [
        ("Can you approve my visa?", "E1", "out_of_scope"),
        ("What's the weather tomorrow?", None, "out_of_scope"),
        ("Is Diwali a holiday in Chennai?", None, "holiday"),
        ("How many sick days do I have left?", "E1006", "personal_balance"),
        ("How many sick days do I have left?", None, "policy"),
        ("What does the code of conduct say about gifts?", None, "policy"),
    ],
)
def test_keyword_classify(question: str, employee_id: str | None, intent: str) -> None:
    assert keyword_classify(question, employee_id) == intent


def test_mermaid_has_all_nodes() -> None:
    diagram = mermaid()
    for node in ("classify", "retrieve", "call_tools", "answer", "handoff"):
        assert node in diagram

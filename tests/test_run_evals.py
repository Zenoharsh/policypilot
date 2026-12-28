"""The eval runner's scoring, triage, regression check and report (no LLM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent.state import AgentState
from evals.run_evals import (
    GoldenCase,
    contains,
    load_golden,
    provider_failure,
    regression_check,
    run_all,
    score,
    triage,
    write_report,
)


def case(**overrides: Any) -> GoldenCase:
    base: dict[str, Any] = dict(
        id="t01",
        question="How many EL days carry over?",
        employee_id=None,
        expect_intent="policy",
        must_contain=["10"],
        must_cite=["LEAVE-3.2"],
        expect_handoff=False,
        category="policy",
    )
    base.update(overrides)
    return GoldenCase(**base)


GOOD: AgentState = {
    "intent": "policy",
    "answer": "Up to 10 days [LEAVE-3.2].",
    "citations": ["LEAVE-3.2"],
    "handoff": False,
    "confidence": 0.9,
    "retrieved": [
        {
            "clause_id": "LEAVE-3.2",
            "clause_ids": ["LEAVE-3.2"],
            "text": "",
            "source": "leave.md",
            "score": 0.8,
        }
    ],
}


def test_golden_set_shape() -> None:
    cases = load_golden()
    assert len(cases) == 30
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.category] = counts.get(c.category, 0) + 1
    assert counts == {
        "policy": 12,
        "personal_balance": 8,
        "holiday": 4,
        "out_of_scope": 3,
        "tricky": 3,
    }


def test_golden_citations_exist() -> None:
    from rag.chunking import all_clause_ids, load_policy_docs

    known = all_clause_ids(load_policy_docs())
    for c in load_golden():
        assert set(c.must_cite) <= known, c.id


@pytest.mark.parametrize(
    ("answer", "expected", "hit"),
    [
        ("You have 0 sick days.", "0|zero", True),
        ("You have 10 sick days.", "0", False),
        ("Rs 6,000 a night", "6,000|6000", True),
        ("No, it is not paid.", "no", True),
        ("I do not know", "no", False),
        ("17.5 days", "17", False),
    ],
)
def test_contains(answer: str, expected: str, hit: bool) -> None:
    assert contains(answer, expected) is hit


def test_score_pass() -> None:
    checks, problems = score(case(), GOOD)
    assert all(checks.values()) and problems == []


def test_score_reports_each_problem() -> None:
    state: AgentState = {**GOOD, "answer": "Up to 12 days.", "citations": [], "handoff": True}
    checks, problems = score(case(), state)
    assert checks == {"intent": True, "contains": False, "cites": False, "handoff": False}
    assert len(problems) == 3


def test_triage_agent_when_intent_wrong() -> None:
    state: AgentState = {**GOOD, "intent": "holiday"}
    checks, _ = score(case(), state)
    assert triage(case(), state, checks) == "agent"


def test_triage_data_when_clause_not_retrieved() -> None:
    state: AgentState = {**GOOD, "citations": [], "retrieved": []}
    checks, _ = score(case(), state)
    assert triage(case(), state, checks) == "data"


def test_triage_agent_when_clause_was_retrieved_but_not_cited() -> None:
    state: AgentState = {**GOOD, "citations": []}
    checks, _ = score(case(), state)
    assert triage(case(), state, checks) == "agent"


def test_triage_tool_on_unexpected_tool_error() -> None:
    c = case(expect_intent="personal_balance", must_contain=["14"], must_cite=[])
    state: AgentState = {
        "intent": "personal_balance",
        "answer": "Try later.",
        "tool_results": [
            {"tool": "get_leave_balance", "args": {}, "result": {"error": "unavailable"}}
        ],
    }
    checks, _ = score(c, state)
    assert triage(c, state, checks) == "tool"


def test_expected_tool_error_is_not_blamed_on_the_tool() -> None:
    c = case(
        expect_intent="personal_balance",
        must_contain=["ID"],
        must_cite=[],
        expect_tool_error="not_found",
    )
    state: AgentState = {
        "intent": "personal_balance",
        "answer": "Sorry.",
        "tool_results": [
            {"tool": "get_leave_balance", "args": {}, "result": {"error": "not_found"}}
        ],
    }
    checks, _ = score(c, state)
    assert triage(c, state, checks) == "agent"


def test_regression_check() -> None:
    baseline = {"gemini": {"pass_rate": 0.90, "model_id": "m"}}
    assert regression_check("gemini", 0.86, baseline, 5)[0] is True
    ok, msg = regression_check("gemini", 0.80, baseline, 5)
    assert ok is False and "REGRESSION" in msg
    assert regression_check("ollama", 0.10, baseline, 5)[0] is True  # no baseline yet


class FakeApp:
    def __init__(self, states: dict[str, AgentState | Exception]) -> None:
        self.states = states

    async def ainvoke(self, inp: dict[str, Any]) -> AgentState:
        result = self.states[inp["question"]]
        if isinstance(result, Exception):
            raise result
        return result


async def test_run_all_and_report(tmp_path: Path) -> None:
    good, bad, crash = (
        case(id="a", question="q1"),
        case(id="b", question="q2"),
        case(id="c", question="q3"),
    )
    app = FakeApp({"q1": GOOD, "q2": {**GOOD, "intent": "holiday"}, "q3": RuntimeError("boom")})
    results = await run_all(app, [good, bad, crash])
    assert [r.passed for r in results] == [True, False, False]
    assert results[1].cause == "agent" and "agent crashed" in results[2].problems[0]

    report = tmp_path / "report.md"
    text = write_report(
        report, "gemini", "gemini-x", results, "OK", {"pass_rate": 1.0, "model_id": "gemini-old"}
    )
    assert report.read_text() == text
    assert "1/3 = 33.3%" in text
    assert "Model changed since baseline: gemini-old -> gemini-x" in text
    assert "| agent | 2 |" in text


async def test_provider_failure_stops_and_invalidates_the_run(tmp_path: Path) -> None:
    # The keyword fallback can still produce a "correct" state; it must not count as a pass.
    down: AgentState = {**GOOD, "llm_error": "GoogleRateLimitError: 429 quota"}
    app = FakeApp({"q1": GOOD, "q2": down, "q3": GOOD})
    cases = [case(id=i, question=q) for i, q in (("a", "q1"), ("b", "q2"), ("c", "q3"))]
    results = await run_all(app, cases, retry_waits=(0.0,))
    assert [(r.id, r.passed, r.cause) for r in results] == [
        ("a", True, None),
        ("b", False, "provider"),
    ]
    assert "429 quota" in (provider_failure(results) or "")
    text = write_report(tmp_path / "r.md", "gemini", "m", results, "INVALID RUN", None)
    assert "not measured (invalid run)" in text and "50.0%" not in text


async def test_transient_provider_failure_is_retried() -> None:
    class Flaky:
        calls = 0

        async def ainvoke(self, inp: dict[str, Any]) -> AgentState:
            self.calls += 1
            return {**GOOD, "llm_error": "503"} if self.calls == 1 else GOOD

    results = await run_all(Flaky(), [case()], retry_waits=(0.0,))
    assert results[0].passed and provider_failure(results) is None


def test_invalid_run_exits_2_and_keeps_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import run_evals

    async def fake_evaluate(model: str, cases: list[GoldenCase]) -> Any:
        app = FakeApp({cases[0].question: {**GOOD, "llm_error": "429"}})
        return await run_all(app, cases[:1], retry_waits=())

    monkeypatch.setattr(run_evals, "evaluate", fake_evaluate)
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}")
    argv = ["--model", "gemini", "--baseline", str(baseline), "--update-baseline"]
    assert run_evals.main([*argv, "--report", str(tmp_path / "r.md")]) == 2
    assert baseline.read_text() == "{}"

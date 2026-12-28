"""Run the agent on every golden case, score it, triage failures and guard against regressions.

    python -m evals.run_evals --model gemini
    python -m evals.run_evals --model ollama --report evals/reports/ollama.md
    python -m evals.run_evals --model gemini --update-baseline   # accept the new pass rate

Each case checks four things: intent, required text, required citations and handoff. Every
failure gets a likely cause:

* tool  - an HR tool returned an error (other than one the case expects) or no data
* data  - a clause the answer must cite was not in the retrieved chunks or ontology rules
* agent - the right data was there, but the routing or the answer was wrong

If the LLM provider itself fails (quota, outage) and retries do not help, the run stops and is
reported as INVALID (exit 2): a case the model never saw says nothing about the agent.

The run fails (exit 1) when the pass rate drops more than ``--max-drop`` points below the
baseline for that model in ``evals/baseline.json``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from agent.nodes import Deps
from agent.state import AgentState

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden.jsonl"
BASELINE = HERE / "baseline.json"
REPORT = HERE / "report.md"

Cause = Literal["tool", "data", "agent", "provider"]
PROVIDER_RETRY_WAITS_S = (30.0, 60.0)
EXPECTED_CASE_KEYS = {
    "id",
    "question",
    "employee_id",
    "expect_intent",
    "must_contain",
    "must_cite",
    "expect_handoff",
}


@dataclass(frozen=True)
class GoldenCase:
    id: str
    question: str
    employee_id: str | None
    expect_intent: str
    must_contain: list[str]
    must_cite: list[str]
    expect_handoff: bool
    category: str = "uncategorised"
    expect_tool_error: str | None = None
    note: str | None = None


@dataclass
class CaseResult:
    id: str
    category: str
    question: str
    passed: bool
    checks: dict[str, bool]
    problems: list[str]
    cause: Cause | None
    intent: str | None
    answer: str
    citations: list[str]
    retrieved_clauses: list[str]
    tool_errors: list[str]
    confidence: float
    handoff: bool
    seconds: float
    error: str | None = None
    state: dict[str, Any] = field(default_factory=dict)


def load_golden(path: Path = GOLDEN) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            missing = EXPECTED_CASE_KEYS - raw.keys()
            if missing:
                raise ValueError(f"{path}:{n} is missing {sorted(missing)}")
            cases.append(GoldenCase(**raw))
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("golden case ids must be unique")
    return cases


def contains(answer: str, expected: str) -> bool:
    """True if any '|'-separated alternative appears in ``answer`` as a whole token.

    Matching is case-insensitive and respects token edges, so "0" does not match "10" and
    "no" does not match "not"; "6,000" matches "Rs 6,000".
    """
    for alternative in expected.split("|"):
        alt = alternative.strip()
        if alt and re.search(rf"(?<![\w.,]){re.escape(alt)}(?![\w]|[.,]\d)", answer, re.I):
            return True
    return False


def score(case: GoldenCase, state: AgentState) -> tuple[dict[str, bool], list[str]]:
    answer = state.get("answer", "")
    citations = set(state.get("citations") or [])
    checks = {
        "intent": state.get("intent") == case.expect_intent,
        "contains": all(contains(answer, m) for m in case.must_contain),
        "cites": set(case.must_cite) <= citations,
        "handoff": bool(state.get("handoff", False)) == case.expect_handoff,
    }
    problems: list[str] = []
    if not checks["intent"]:
        problems.append(f"intent {state.get('intent')!r} != {case.expect_intent!r}")
    if not checks["contains"]:
        missing = [m for m in case.must_contain if not contains(answer, m)]
        problems.append(f"answer lacks {missing}")
    if not checks["cites"]:
        lacking = sorted(set(case.must_cite) - citations)
        problems.append(f"citations {sorted(citations)} lack {lacking}")
    if not checks["handoff"]:
        problems.append(f"handoff {bool(state.get('handoff'))} != {case.expect_handoff}")
    return checks, problems


def evidence_clauses(state: AgentState) -> set[str]:
    ids: set[str] = set()
    for chunk in state.get("retrieved") or []:
        ids.update(chunk.get("clause_ids") or [chunk["clause_id"]])
    for rule in (state.get("rules") or {}).get("leave_types", {}).values():
        ids.update(rule.get("clauses", []))
    return ids


def tool_errors(state: AgentState) -> list[str]:
    return [
        str(t["result"]["error"])
        for t in state.get("tool_results") or []
        if isinstance(t.get("result"), dict) and "error" in t["result"]
    ]


def triage(case: GoldenCase, state: AgentState, checks: dict[str, bool]) -> Cause:
    """Best guess at where a failing case broke: agent, tool or data."""
    if not checks["intent"]:
        return "agent"  # routing went wrong before any data was fetched
    unexpected = [e for e in tool_errors(state) if e != case.expect_tool_error]
    if unexpected:
        return "tool"
    needs_tool = case.expect_intent in ("personal_balance", "holiday") and not case.expect_handoff
    if needs_tool and not (state.get("tool_results") or []):
        return "tool"
    if not set(case.must_cite) <= evidence_clauses(state):
        return "data"
    return "agent"


async def run_case(app: Any, case: GoldenCase) -> CaseResult:
    t0 = time.perf_counter()
    error: str | None = None
    try:
        state: AgentState = await app.ainvoke(
            {"question": case.question, "employee_id": case.employee_id}
        )
    except Exception as exc:  # one broken case must not stop the run
        error = f"{type(exc).__name__}: {exc}"
        state = {}
    seconds = time.perf_counter() - t0
    checks, problems = score(case, state)
    llm_error = state.get("llm_error")
    if llm_error:
        problems = [f"LLM provider failed: {llm_error[:300]}"]
    if error:
        problems.insert(0, f"agent crashed: {error}")
    passed = all(checks.values()) and error is None and not llm_error
    cause: Cause | None = None
    if not passed:
        cause = "provider" if llm_error else "agent" if error else triage(case, state, checks)
    return CaseResult(
        id=case.id,
        category=case.category,
        question=case.question,
        passed=passed,
        checks=checks,
        problems=problems,
        cause=cause,
        intent=state.get("intent"),
        answer=state.get("answer", ""),
        citations=list(state.get("citations") or []),
        retrieved_clauses=[c["clause_id"] for c in state.get("retrieved") or []],
        tool_errors=tool_errors(state),
        confidence=float(state.get("confidence", 0.0)),
        handoff=bool(state.get("handoff", False)),
        seconds=round(seconds, 2),
        error=error,
        state={k: v for k, v in state.items() if k != "retrieved"},
    )


async def run_all(
    app: Any, cases: list[GoldenCase], retry_waits: tuple[float, ...] = PROVIDER_RETRY_WAITS_S
) -> list[CaseResult]:
    """Run cases in order. Stops early if the LLM provider stays down after retries."""
    results = []
    for case in cases:
        result = await run_case(app, case)
        for wait in retry_waits:
            if result.cause != "provider":
                break
            print(f"  {case.id} LLM provider failed; retrying in {wait:.0f}s", flush=True)
            await asyncio.sleep(wait)
            result = await run_case(app, case)
        mark = "PASS" if result.passed else f"FAIL ({result.cause})"
        print(f"  {case.id} {mark:<13} {result.seconds:>6.1f}s  {case.question}", flush=True)
        results.append(result)
        if result.cause == "provider":
            print(f"  stopping: {result.problems[0]}", flush=True)
            break
    return results


def provider_failure(results: list[CaseResult]) -> str | None:
    """The provider error that makes this run invalid, if there was one."""
    return next((r.problems[0] for r in results if r.cause == "provider"), None)


# ---------------------------------------------------------------- baseline + report


def load_baseline(path: Path = BASELINE) -> dict[str, Any]:
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def regression_check(
    model: str, pass_rate: float, baseline: dict[str, Any], max_drop: float
) -> tuple[bool, str]:
    """Return (ok, message). ``max_drop`` is in percentage points."""
    entry = baseline.get(model)
    if not entry:
        return True, (
            f"No baseline for '{model}' yet. Run with --update-baseline to accept "
            f"{pass_rate:.1%} as the baseline."
        )
    base = float(entry["pass_rate"])
    drop = (base - pass_rate) * 100
    if drop > max_drop:
        return False, (
            f"REGRESSION: pass rate {pass_rate:.1%} is {drop:.1f} points below the "
            f"baseline {base:.1%} (allowed drop: {max_drop:g} points)."
        )
    return True, (
        f"OK: pass rate {pass_rate:.1%} vs baseline {base:.1%} "
        f"({-drop:+.1f} points; allowed drop {max_drop:g})."
    )


def write_report(
    path: Path,
    model: str,
    model_id: str,
    results: list[CaseResult],
    verdict: str,
    baseline_entry: dict[str, Any] | None,
) -> str:
    passed = sum(r.passed for r in results)
    total = len(results)
    causes = Counter(r.cause for r in results if not r.passed)
    by_category: dict[str, list[CaseResult]] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r)

    lines = [
        f"# Eval report: {model} ({model_id})",
        "",
        f"- Run at: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        (
            "- Pass rate: **not measured (invalid run)**"
            if provider_failure(results)
            else f"- Pass rate: **{passed}/{total} = {passed / total:.1%}**"
            if total
            else "- No cases"
        ),
        f"- {verdict}",
    ]
    if baseline_entry and baseline_entry.get("model_id") not in (None, model_id):
        lines.append(f"- Model changed since baseline: {baseline_entry['model_id']} -> {model_id}")
    lines += ["", "## By category", "", "| Category | Passed |", "|---|---|"]
    for cat, rs in by_category.items():
        lines.append(f"| {cat} | {sum(r.passed for r in rs)}/{len(rs)} |")
    lines += ["", "## Failures by cause", "", "| Cause | Count |", "|---|---|"]
    for cause in ("agent", "tool", "data"):
        lines.append(f"| {cause} | {causes.get(cause, 0)} |")
    lines += [
        "",
        "## Cases",
        "",
        "| ID | Result | Cause | Intent | Citations | Handoff | Problems |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        problems = "; ".join(r.problems).replace("|", "\\|")
        lines.append(
            f"| {r.id} | {'pass' if r.passed else 'FAIL'} | {r.cause or ''} | {r.intent} | "
            f"{', '.join(r.citations)} | {r.handoff} | {problems} |"
        )
    failures = [r for r in results if not r.passed]
    if failures:
        lines += ["", "## Failed answers", ""]
        for r in failures:
            answer = r.answer.replace("\n", " ") or "(empty)"
            lines += [
                f"**{r.id}** ({r.cause}): {r.question}",
                "",
                f"> {answer}",
                "",
                f"Retrieved: {', '.join(r.retrieved_clauses) or 'none'}; "
                f"tool errors: {', '.join(r.tool_errors) or 'none'}",
                "",
            ]
    text = "\n".join(lines) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def print_table(results: list[CaseResult]) -> None:
    print(f"\n{'ID':<5} {'Result':<6} {'Cause':<6} {'Intent':<17} Problems")
    for r in results:
        print(
            f"{r.id:<5} {'pass' if r.passed else 'FAIL':<6} {r.cause or '':<6} "
            f"{r.intent or '-':<17} {'; '.join(r.problems)}"
        )


# ---------------------------------------------------------------- main


async def evaluate(model: str, cases: list[GoldenCase]) -> list[CaseResult]:
    from agent.graph import build_graph
    from agent.llm import get_llm
    from agent.tools import mcp_tool_caller
    from rag.retriever import open_retriever

    retriever = open_retriever()
    async with mcp_tool_caller() as tools:
        app = build_graph(Deps(llm=get_llm(model), retriever=retriever, tools=tools))
        return await run_all(app, cases)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden-dataset evals.")
    parser.add_argument("--model", required=True, choices=["gemini", "ollama"])
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument(
        "--results", type=Path, default=None, help="also write per-case JSONL results here"
    )
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument(
        "--max-drop",
        type=float,
        default=5.0,
        help="allowed drop in pass rate, in percentage points",
    )
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--only", nargs="*", help="run only these case ids")
    args = parser.parse_args(argv)

    from agent.llm import model_id

    cases = load_golden(args.golden)
    if args.only:
        cases = [c for c in cases if c.id in set(args.only)]
    print(f"Running {len(cases)} cases with {args.model} ({model_id(args.model)})")
    results = asyncio.run(evaluate(args.model, cases))

    pass_rate = sum(r.passed for r in results) / len(results) if results else 0.0
    baseline = load_baseline(args.baseline)
    ok, verdict = regression_check(args.model, pass_rate, baseline, args.max_drop)
    invalid = provider_failure(results)
    if invalid:
        ok, verdict = False, f"INVALID RUN at case {len(results)} of {len(cases)}: {invalid}"
    elif args.only:
        ok, verdict = True, "Partial run (--only): baseline not checked."
    write_report(
        args.report, args.model, model_id(args.model), results, verdict, baseline.get(args.model)
    )
    if args.results:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        with args.results.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(asdict(r), default=str) + "\n")

    print_table(results)
    causes = Counter(r.cause for r in results if not r.passed)
    if not invalid:
        print(f"\nPass rate: {pass_rate:.1%}  failures by cause: {dict(causes) or 'none'}")
    print(verdict)
    print(f"Report written to {args.report}")

    if invalid:
        return 2
    if args.update_baseline and not args.only:
        baseline[args.model] = {
            "pass_rate": round(pass_rate, 4),
            "passed": sum(r.passed for r in results),
            "cases": len(results),
            "model_id": model_id(args.model),
            "updated": datetime.now(UTC).strftime("%Y-%m-%d"),
        }
        args.baseline.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"Baseline for {args.model} set to {pass_rate:.1%}")
        return 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

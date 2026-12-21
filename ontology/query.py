"""SPARQL helpers over ``ontology/leave.ttl``.

The ontology holds the stable, structured leave rules that the agent must get exactly
right (limits, eligibility, encashment). See ``docs/DECISIONS.md`` for why these facts live
here and not in the RAG index or the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS

from common.settings import ONTOLOGY_FILE

ACME = Namespace("https://acme-semi.example/hr#")

LEAVE_TYPES = ("EarnedLeave", "SickLeave", "CasualLeave", "ParentalLeave")
REQUIRED_LEAVE_PROPERTIES = (
    "annualEntitlementDays",
    "maxCarryOver",
    "requiresProbationComplete",
    "encashable",
    "maxEncashAtYearEnd",
    "sourceClause",
)


class UnknownLeaveType(KeyError):
    pass


@dataclass(frozen=True)
class LeaveRule:
    leave_type: str
    label: str
    annual_entitlement_days: float
    max_carry_over: int
    requires_probation_complete: bool
    encashable: bool
    max_encash_at_year_end: int
    grades: tuple[str, ...]
    clauses: tuple[str, ...]


@lru_cache(maxsize=4)
def load_graph(path: Path = ONTOLOGY_FILE) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


def _leave_uri(leave_type: str) -> URIRef:
    if leave_type not in LEAVE_TYPES:
        raise UnknownLeaveType(f"Unknown leave type {leave_type!r}; expected one of {LEAVE_TYPES}")
    return ACME[leave_type]


def _single_value(g: Graph, leave_type: str, prop: str) -> Literal:
    rows = list(
        g.query(
            "SELECT ?v WHERE { ?lt ?p ?v }",
            initBindings={"lt": _leave_uri(leave_type), "p": ACME[prop]},
        )
    )
    if len(rows) != 1:
        raise ValueError(f"{leave_type} must have exactly one {prop}, found {len(rows)}")
    value = rows[0][0]  # type: ignore[index]
    assert isinstance(value, Literal)
    return value


def max_carry_over(leave_type: str, g: Graph | None = None) -> int:
    """Maximum days of ``leave_type`` that can be carried into the next year."""
    return int(_single_value(g or load_graph(), leave_type, "maxCarryOver").toPython())


def is_encashable(leave_type: str, g: Graph | None = None) -> bool:
    return bool(_single_value(g or load_graph(), leave_type, "encashable").toPython())


def is_eligible(leave_type: str, grade: str, on_probation: bool, g: Graph | None = None) -> bool:
    """Can an employee of ``grade`` take ``leave_type`` now?"""
    g = g or load_graph()
    applies = g.query(
        "ASK { ?lt acme:appliesToGrade ?grade }",
        initNs={"acme": ACME},
        initBindings={"lt": _leave_uri(leave_type), "grade": ACME[grade.strip().upper()]},
    ).askAnswer
    if not applies:
        return False
    needs_probation_done = bool(
        _single_value(g, leave_type, "requiresProbationComplete").toPython()
    )
    return not (needs_probation_done and on_probation)


def notice_period_days(grade: str, on_probation: bool, g: Graph | None = None) -> int:
    """Notice period from EXIT-1.1: 30 days on probation, else per grade."""
    if on_probation:
        return 30
    g = g or load_graph()
    rows = list(
        g.query(
            "SELECT ?d WHERE { ?grade acme:noticePeriodDays ?d }",
            initNs={"acme": ACME},
            initBindings={"grade": ACME[grade.strip().upper()]},
        )
    )
    if len(rows) != 1:
        raise KeyError(f"Unknown grade {grade!r}")
    value = rows[0][0]  # type: ignore[index]
    assert isinstance(value, Literal)
    return int(value.toPython())


def leave_rule(leave_type: str, g: Graph | None = None) -> LeaveRule:
    """All rules for one leave type, with the clauses they come from."""
    g = g or load_graph()
    uri = _leave_uri(leave_type)
    rows = g.query(
        "SELECT ?label WHERE { ?lt acme:appliesToGrade ?g . ?g rdfs:label ?label }",
        initNs={"acme": ACME, "rdfs": RDFS},
        initBindings={"lt": uri},
    )
    grades = sorted(str(row[0]) for row in rows)  # type: ignore[index]
    clauses = sorted(str(o) for o in g.objects(uri, ACME.sourceClause))
    label = g.value(uri, RDFS.label)
    return LeaveRule(
        leave_type=leave_type,
        label=str(label) if label is not None else leave_type,
        annual_entitlement_days=float(
            _single_value(g, leave_type, "annualEntitlementDays").toPython()
        ),
        max_carry_over=max_carry_over(leave_type, g),
        requires_probation_complete=bool(
            _single_value(g, leave_type, "requiresProbationComplete").toPython()
        ),
        encashable=is_encashable(leave_type, g),
        max_encash_at_year_end=int(_single_value(g, leave_type, "maxEncashAtYearEnd").toPython()),
        grades=tuple(grades),
        clauses=tuple(clauses),
    )


def validate(g: Graph | None = None) -> list[str]:
    """Check every LeaveType has each required property exactly once (sourceClause at
    least once) and every appliesToGrade target is a declared EmployeeGrade.
    Returns a list of problems; an empty list means the ontology is valid."""
    g = g or load_graph()
    problems: list[str] = []
    for lt in sorted(g.subjects(RDF.type, ACME.LeaveType), key=str):
        name = str(lt).rsplit("#", 1)[-1]
        for prop in REQUIRED_LEAVE_PROPERTIES:
            count = len(list(g.objects(lt, ACME[prop])))
            if prop == "sourceClause":
                if count == 0:
                    problems.append(f"{name}: missing {prop}")
            elif count != 1:
                problems.append(f"{name}: expected exactly one {prop}, found {count}")
        for grade in g.objects(lt, ACME.appliesToGrade):
            if (grade, RDF.type, ACME.EmployeeGrade) not in g:
                problems.append(f"{name}: appliesToGrade {grade} is not an EmployeeGrade")
        carry = g.value(lt, ACME.maxCarryOver)
        if isinstance(carry, Literal) and int(carry.toPython()) < 0:
            problems.append(f"{name}: maxCarryOver must be >= 0")
    declared = {str(s).rsplit("#", 1)[-1] for s in g.subjects(RDF.type, ACME.LeaveType)}
    for expected in LEAVE_TYPES:
        if expected not in declared:
            problems.append(f"{expected}: not declared as a LeaveType")
    return problems


if __name__ == "__main__":
    issues = validate()
    print("ontology OK" if not issues else "\n".join(issues))
    for lt in LEAVE_TYPES:
        print(leave_rule(lt))

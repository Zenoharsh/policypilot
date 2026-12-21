from __future__ import annotations

import pytest
from rdflib import Graph

from common.settings import ONTOLOGY_FILE
from ontology.query import (
    LEAVE_TYPES,
    UnknownLeaveType,
    is_eligible,
    is_encashable,
    leave_rule,
    max_carry_over,
    notice_period_days,
    validate,
)
from rag.chunking import all_clause_ids, load_policy_docs


def test_ontology_is_valid() -> None:
    assert validate() == []


def test_carry_over_limits() -> None:
    assert max_carry_over("EarnedLeave") == 10
    assert max_carry_over("SickLeave") == 0
    assert max_carry_over("CasualLeave") == 0


def test_probation_eligibility() -> None:
    assert is_eligible("EarnedLeave", "G2", on_probation=True) is False
    assert is_eligible("EarnedLeave", "G2", on_probation=False) is True
    assert is_eligible("CasualLeave", "G2", on_probation=True) is True
    assert is_eligible("SickLeave", "g3", on_probation=True) is True  # grade is normalised
    assert is_eligible("ParentalLeave", "G1", on_probation=True) is True


def test_unknown_grade_is_not_eligible() -> None:
    assert is_eligible("EarnedLeave", "G9", on_probation=False) is False


def test_unknown_leave_type_raises() -> None:
    with pytest.raises(UnknownLeaveType):
        max_carry_over("HolidayLeave")


def test_encashment() -> None:
    assert is_encashable("EarnedLeave") is True
    assert is_encashable("SickLeave") is False


def test_notice_period() -> None:
    assert notice_period_days("G3", on_probation=False) == 60
    assert notice_period_days("G4", on_probation=False) == 90
    assert notice_period_days("G6", on_probation=True) == 30


def test_rule_clauses_exist_in_policy_documents() -> None:
    known = all_clause_ids(load_policy_docs())
    for lt in LEAVE_TYPES:
        rule = leave_rule(lt)
        assert rule.clauses, lt
        assert set(rule.clauses) <= known, f"{lt} cites unknown clauses"
        assert rule.grades == ("G1", "G2", "G3", "G4", "G5", "G6")


def test_validate_catches_broken_entries() -> None:
    g = Graph()
    g.parse(ONTOLOGY_FILE, format="turtle")
    g.update("""
        PREFIX acme: <https://acme-semi.example/hr#>
        DELETE WHERE { acme:SickLeave acme:maxCarryOver ?v } ;
        INSERT DATA { acme:CasualLeave acme:encashable true ;
                                       acme:appliesToGrade acme:G99 }
    """)
    problems = validate(g)
    assert any("SickLeave: expected exactly one maxCarryOver, found 0" in p for p in problems)
    assert any("CasualLeave: expected exactly one encashable, found 2" in p for p in problems)
    assert any("G99" in p for p in problems)

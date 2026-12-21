"""Consistency checks on the fake company data, and the chunkers (no models needed)."""

from __future__ import annotations

import json
import re
from datetime import date

from common.settings import EMPLOYEES_FILE, HOLIDAYS_FILE, POLICY_DIR
from ontology.query import max_carry_over
from rag.chunking import (
    all_clause_ids,
    chunk_by_section,
    chunk_fixed,
    load_policy_docs,
    parse_sections,
)


def test_eight_policy_documents_with_unique_clause_ids() -> None:
    docs = load_policy_docs()
    assert len(docs) == 8
    ids = [s.clause_id for d in docs for s in parse_sections(d)]
    assert len(ids) == len(set(ids))


def test_section_chunks_one_per_clause() -> None:
    docs = load_policy_docs()
    chunks = chunk_by_section(docs)
    assert {c.clause_id for c in chunks} == all_clause_ids(docs)
    leave = next(c for c in chunks if c.clause_id == "LEAVE-3.2")
    assert "10 days" in leave.text and leave.text.startswith("Acme Semiconductors: Leave Policy")


def test_fixed_chunks_respect_size_and_cover_every_clause() -> None:
    docs = load_policy_docs()
    chunks = chunk_fixed(docs, size=500, overlap=50)
    assert all(len(c.text) <= 500 for c in chunks)
    covered = {cid for c in chunks for cid in c.clause_ids}
    assert covered == all_clause_ids(docs)
    assert all(c.clause_id in c.clause_ids for c in chunks)


def test_holiday_api_data_matches_policy_document() -> None:
    md = (POLICY_DIR / "holidays.md").read_text(encoding="utf-8")
    data = json.loads(HOLIDAYS_FILE.read_text(encoding="utf-8"))["2027"]
    assert set(data) == {"Bengaluru", "Hyderabad", "Chennai"}
    for city, holidays in data.items():
        assert len(holidays) == 10, city
        for h in holidays:
            d = date.fromisoformat(h["date"])
            line = f"- {d.day} {d.strftime('%B')} 2027 ({d.strftime('%A')}): {h['name']}"
            assert line in md, f"{city}: {line!r} missing from holidays.md"


def test_employee_data_is_consistent_with_policy() -> None:
    data = json.loads(EMPLOYEES_FILE.read_text(encoding="utf-8"))
    employees = data["employees"]
    assert len(employees) == 10
    as_of = date.fromisoformat(data["as_of"])
    months_elapsed = as_of.month - 1  # credits on the last working day of Jan..May
    max_earned = max_carry_over("EarnedLeave") + 1.5 * months_elapsed
    for e in employees:
        assert re.fullmatch(r"E\d{4}", e["id"])
        assert e["city"] in {"Bengaluru", "Hyderabad", "Chennai"}
        assert re.fullmatch(r"G[1-6]", e["grade"])
        assert date.fromisoformat(e["joined_on"]) <= as_of
        bal = e["leave_balance"]
        assert 0 <= bal["earned"] <= max_earned, e["id"]
        assert 0 <= bal["sick"] <= 12 and 0 <= bal["casual"] <= 6
    # the edge cases the golden set relies on
    by_id = {e["id"]: e for e in employees}
    assert by_id["E1007"]["leave_balance"]["sick"] == 0
    assert by_id["E1005"]["joined_on"][:7] == data["as_of"][:7]  # joined this month

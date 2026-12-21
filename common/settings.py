"""Paths and environment settings shared by every package."""

from __future__ import annotations

import json
import os
from datetime import date
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
POLICY_DIR = DATA_DIR / "policies"
EMPLOYEES_FILE = DATA_DIR / "employees.json"
HOLIDAYS_FILE = DATA_DIR / "holidays.json"
ONTOLOGY_FILE = REPO_ROOT / "ontology" / "leave.ttl"
CHROMA_DIR = REPO_ROOT / ".chroma"

SUPPORTED_CITIES = ("Bengaluru", "Hyderabad", "Chennai")
PROBATION_MONTHS = 6


def env(name: str, default: str) -> str:
    """Read an environment variable, falling back to ``default`` when unset or empty."""
    value = os.environ.get(name, "")
    return value if value else default


@lru_cache(maxsize=1)
def _data_as_of() -> date:
    with EMPLOYEES_FILE.open(encoding="utf-8") as f:
        return date.fromisoformat(json.load(f)["as_of"])


def company_today() -> date:
    """The date the fake company lives on.

    Leave balances in ``data/employees.json`` are a snapshot, so "today" is pinned to that
    snapshot's ``as_of`` date. This keeps probation status and the eval answers stable no
    matter when the code runs. Override with ``ACME_TODAY=YYYY-MM-DD``.
    """
    override = os.environ.get("ACME_TODAY")
    return date.fromisoformat(override) if override else _data_as_of()

"""Fake HR REST API for Acme Semiconductors.

It behaves like a flaky internal service on purpose, so the MCP tool wrappers have something
real to handle:

* every data endpoint needs ``Authorization: Bearer <HR_API_TOKEN>`` (401 otherwise);
* ``FAILURE_RATE`` (default 0.2) of requests fail with 503;
* ``SLOW_RATE`` (default 0.1) of requests sleep ``SLOW_SECONDS`` (default 3 s) first.

Run it with ``uvicorn hr_api.app:app --port 8001``.
"""

from __future__ import annotations

import asyncio
import json
import random
import secrets
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel

from common.settings import (
    EMPLOYEES_FILE,
    HOLIDAYS_FILE,
    PROBATION_MONTHS,
    SUPPORTED_CITIES,
    company_today,
    env,
)


class LeaveBalanceOut(BaseModel):
    employee_id: str
    earned: float
    sick: float
    casual: float


class EmployeeOut(BaseModel):
    employee_id: str
    name: str
    city: str
    grade: str
    joined_on: date
    probation_ends_on: date
    on_probation: bool
    as_of: date


class HolidayOut(BaseModel):
    date: date
    name: str


class HolidayListOut(BaseModel):
    city: str
    year: int
    holidays: list[HolidayOut]


@dataclass(frozen=True)
class ChaosConfig:
    failure_rate: float
    slow_rate: float
    slow_seconds: float


def add_months(d: date, months: int) -> date:
    """Add calendar months, clamping the day to the end of the target month."""
    month_index = d.month - 1 + months
    year = d.year + month_index // 12
    month = month_index % 12 + 1
    days_in_month = [31, 29 if _is_leap(year) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return date(year, month, min(d.day, days_in_month[month - 1]))


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _load_employees() -> dict[str, dict[str, Any]]:
    with EMPLOYEES_FILE.open(encoding="utf-8") as f:
        return {e["id"]: e for e in json.load(f)["employees"]}


def _load_holidays() -> dict[str, dict[str, list[dict[str, str]]]]:
    with HOLIDAYS_FILE.open(encoding="utf-8") as f:
        data: dict[str, dict[str, list[dict[str, str]]]] = json.load(f)
        return data


def create_app(
    token: str | None = None,
    failure_rate: float | None = None,
    slow_rate: float | None = None,
    slow_seconds: float | None = None,
    seed: int | None = None,
) -> FastAPI:
    """Build the app. Arguments override the environment (handy in tests)."""
    expected_token = token if token is not None else env("HR_API_TOKEN", "dev-token-change-me")
    chaos = ChaosConfig(
        failure_rate=(
            failure_rate if failure_rate is not None else float(env("FAILURE_RATE", "0.2"))
        ),
        slow_rate=slow_rate if slow_rate is not None else float(env("SLOW_RATE", "0.1")),
        slow_seconds=(
            slow_seconds if slow_seconds is not None else float(env("SLOW_SECONDS", "3"))
        ),
    )
    seed_env = env("CHAOS_SEED", "")
    rng = random.Random(seed if seed is not None else (int(seed_env) if seed_env else None))
    employees = _load_employees()
    holidays = _load_holidays()

    app = FastAPI(title="Acme HR API (fake)", version="1.0")

    async def check_auth(authorization: Annotated[str | None, Header()] = None) -> None:
        scheme, _, presented = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(presented, expected_token):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    async def chaos_monkey() -> None:
        if rng.random() < chaos.slow_rate:
            await asyncio.sleep(chaos.slow_seconds)
        if rng.random() < chaos.failure_rate:
            raise HTTPException(status_code=503, detail="HR system temporarily unavailable")

    guarded = [Depends(check_auth), Depends(chaos_monkey)]

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    def _employee(employee_id: str) -> dict[str, Any]:
        emp = employees.get(employee_id.strip().upper())
        if emp is None:
            raise HTTPException(status_code=404, detail=f"No employee with id {employee_id}")
        return emp

    @app.get("/employees/{employee_id}", dependencies=guarded)
    async def get_employee(employee_id: str) -> EmployeeOut:
        emp = _employee(employee_id)
        joined = date.fromisoformat(emp["joined_on"])
        probation_ends = add_months(joined, PROBATION_MONTHS)
        today = company_today()
        return EmployeeOut(
            employee_id=emp["id"],
            name=emp["name"],
            city=emp["city"],
            grade=emp["grade"],
            joined_on=joined,
            probation_ends_on=probation_ends,
            on_probation=today < probation_ends,
            as_of=today,
        )

    @app.get("/employees/{employee_id}/leave-balance", dependencies=guarded)
    async def get_leave_balance(employee_id: str) -> LeaveBalanceOut:
        emp = _employee(employee_id)
        return LeaveBalanceOut(employee_id=emp["id"], **emp["leave_balance"])

    @app.get("/holidays", dependencies=guarded)
    async def get_holidays(
        city: Annotated[str, Query(min_length=1)],
        year: Annotated[int, Query(ge=2000, le=2100)],
    ) -> HolidayListOut:
        canonical = {c.lower(): c for c in SUPPORTED_CITIES}.get(city.strip().lower())
        if canonical is None:
            raise HTTPException(
                status_code=404,
                detail=f"No office in {city}. Offices: {', '.join(SUPPORTED_CITIES)}",
            )
        by_city = holidays.get(str(year))
        if by_city is None:
            raise HTTPException(status_code=404, detail=f"No holiday calendar published for {year}")
        return HolidayListOut(
            city=canonical,
            year=year,
            holidays=[
                HolidayOut(date=date.fromisoformat(h["date"]), name=h["name"])
                for h in by_city[canonical]
            ],
        )

    return app


app = create_app()

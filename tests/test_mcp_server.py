"""The MCP tools turn every failure into data the model can act on."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from mcp_server import server
from mcp_server.hr_client import (
    CalendarNotFound,
    EmployeeNotFound,
    Holiday,
    HRAuthError,
    HRUnavailable,
    LeaveBalance,
)


class FakeClient:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc = exc
        self.calls: list[tuple[str, Any]] = []

    def _maybe_raise(self) -> None:
        if self.exc is not None:
            raise self.exc

    def get_leave_balance(self, employee_id: str) -> LeaveBalance:
        self.calls.append(("balance", employee_id))
        self._maybe_raise()
        return LeaveBalance(employee_id, 14.0, 9.0, 4.0)

    def get_holidays(self, city: str, year: int) -> list[Holiday]:
        self.calls.append(("holidays", (city, year)))
        self._maybe_raise()
        return [Holiday(date(2027, 1, 14), "Pongal")]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    client = FakeClient()
    monkeypatch.setattr(server, "get_client", lambda: client)
    return client


async def test_balance_success_normalises_id(fake: FakeClient) -> None:
    result = await server.get_leave_balance(" e1001 ")
    assert result == {"employee_id": "E1001", "earned": 14.0, "sick": 9.0, "casual": 4.0}
    assert fake.calls == [("balance", "E1001")]


async def test_invalid_id_is_rejected_without_calling_hr(fake: FakeClient) -> None:
    result = await server.get_leave_balance("Priya")
    assert result["error"] == "invalid_input" and fake.calls == []


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (EmployeeNotFound("No employee with id E9999"), "not_found"),
        (HRUnavailable("down"), "unavailable"),
        (HRAuthError("bad token"), "auth_error"),
    ],
)
async def test_errors_come_back_as_data(fake: FakeClient, exc: Exception, code: str) -> None:
    fake.exc = exc
    result = await server.get_leave_balance("E9999")
    assert result["error"] == code
    assert result["message"]  # always tells the model what to do next
    assert "Traceback" not in result["message"]


async def test_unavailable_message_tells_user_to_retry_later(fake: FakeClient) -> None:
    fake.exc = HRUnavailable("down")
    result = await server.get_leave_balance("E1001")
    assert "try again later" in result["message"]


async def test_holidays_success_and_city_normalisation(fake: FakeClient) -> None:
    result = await server.get_holidays("chennai", 2027)
    assert result == {
        "city": "Chennai",
        "year": 2027,
        "holidays": [{"date": "2027-01-14", "name": "Pongal"}],
    }


async def test_holidays_unknown_city(fake: FakeClient) -> None:
    result = await server.get_holidays("Pune", 2027)
    assert result["error"] == "invalid_input" and "Bengaluru" in result["message"]
    assert fake.calls == []


async def test_holidays_missing_calendar(fake: FakeClient) -> None:
    fake.exc = CalendarNotFound("No holiday calendar published for 2031")
    result = await server.get_holidays("Chennai", 2031)
    assert result["error"] == "not_found"


async def test_tools_are_registered_with_descriptions() -> None:
    tools = {t.name: t for t in await server.mcp.list_tools()}
    assert set(tools) == {"get_leave_balance", "get_employee_profile", "get_holidays"}
    assert all(t.description for t in tools.values())

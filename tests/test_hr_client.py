from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest

from mcp_server.hr_client import (
    CalendarNotFound,
    EmployeeNotFound,
    HRAuthError,
    HRClient,
    HRError,
    HRUnavailable,
)

BALANCE = {"employee_id": "E1004", "earned": 16.0, "sick": 12.0, "casual": 5.0}


def scripted(
    responses: list[httpx.Response | Exception],
) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = responses[min(len(seen) - 1, len(responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.MockTransport(handler), seen


def make_client(
    transport: httpx.MockTransport, sleeps: list[float], max_retries: int = 3
) -> HRClient:
    record: Callable[[float], None] = sleeps.append
    return HRClient(
        "http://hr.test", "secret", max_retries=max_retries, transport=transport, sleep=record
    )


def test_retries_on_503_then_succeeds() -> None:
    transport, seen = scripted(
        [httpx.Response(503), httpx.Response(503), httpx.Response(200, json=BALANCE)]
    )
    sleeps: list[float] = []
    balance = make_client(transport, sleeps).get_leave_balance("E1004")
    assert balance.earned == 16.0 and balance.casual == 5.0
    assert len(seen) == 3
    assert sleeps == [0.5, 1.0]  # exponential backoff


def test_gives_up_after_max_retries() -> None:
    transport, seen = scripted([httpx.Response(503)])
    sleeps: list[float] = []
    with pytest.raises(HRUnavailable, match="after 3 retries"):
        make_client(transport, sleeps).get_leave_balance("E1004")
    assert len(seen) == 4  # 1 attempt + 3 retries
    assert sleeps == [0.5, 1.0, 2.0]


def test_retries_on_timeout() -> None:
    transport, seen = scripted([httpx.ReadTimeout("slow"), httpx.Response(200, json=BALANCE)])
    sleeps: list[float] = []
    assert make_client(transport, sleeps).get_leave_balance("E1004").sick == 12.0
    assert len(seen) == 2 and sleeps == [0.5]


def test_retries_on_connection_error() -> None:
    transport, seen = scripted([httpx.ConnectError("refused"), httpx.Response(200, json=BALANCE)])
    assert make_client(transport, []).get_leave_balance("E1004").earned == 16.0
    assert len(seen) == 2


def test_no_retry_on_401() -> None:
    transport, seen = scripted([httpx.Response(401, json={"detail": "bad token"})])
    sleeps: list[float] = []
    with pytest.raises(HRAuthError):
        make_client(transport, sleeps).get_leave_balance("E1004")
    assert len(seen) == 1 and sleeps == []


def test_404_raises_employee_not_found_without_retry() -> None:
    transport, seen = scripted([httpx.Response(404, json={"detail": "No employee with id E9999"})])
    with pytest.raises(EmployeeNotFound, match="E9999"):
        make_client(transport, []).get_leave_balance("E9999")
    assert len(seen) == 1


def test_404_on_holidays_raises_calendar_not_found() -> None:
    transport, _ = scripted([httpx.Response(404, json={"detail": "No holiday calendar for 2030"})])
    with pytest.raises(CalendarNotFound):
        make_client(transport, []).get_holidays("Chennai", 2030)


def test_unexpected_status_is_not_retried() -> None:
    transport, seen = scripted([httpx.Response(500, text="boom")])
    with pytest.raises(HRError, match="500"):
        make_client(transport, []).get_leave_balance("E1004")
    assert len(seen) == 1


def test_sends_bearer_token_and_query_params() -> None:
    transport, seen = scripted(
        [
            httpx.Response(
                200,
                json={
                    "city": "Chennai",
                    "year": 2027,
                    "holidays": [{"date": "2027-01-14", "name": "Pongal"}],
                },
            )
        ]
    )
    holidays = make_client(transport, []).get_holidays("Chennai", 2027)
    assert holidays[0].name == "Pongal" and holidays[0].date.month == 1
    assert seen[0].headers["Authorization"] == "Bearer secret"
    assert seen[0].url.params["city"] == "Chennai" and seen[0].url.params["year"] == "2027"


def test_zero_retries_means_single_attempt() -> None:
    transport, seen = scripted([httpx.Response(503)])
    with pytest.raises(HRUnavailable):
        make_client(transport, [], max_retries=0).get_leave_balance("E1004")
    assert len(seen) == 1


def test_empty_token_is_rejected_up_front() -> None:
    with pytest.raises(HRAuthError):
        HRClient("http://hr.test", "")

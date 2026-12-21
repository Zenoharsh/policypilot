from __future__ import annotations

from fastapi.testclient import TestClient

from hr_api.app import add_months, create_app

AUTH = {"Authorization": "Bearer t0ken"}


def client(failure_rate: float = 0.0) -> TestClient:
    return TestClient(create_app(token="t0ken", failure_rate=failure_rate, slow_rate=0.0, seed=1))


def test_requires_bearer_token() -> None:
    c = client()
    assert c.get("/employees/E1001/leave-balance").status_code == 401
    assert (
        c.get(
            "/employees/E1001/leave-balance", headers={"Authorization": "Bearer wrong"}
        ).status_code
        == 401
    )
    assert c.get("/health").status_code == 200  # health is open


def test_leave_balance() -> None:
    r = client().get("/employees/E1007/leave-balance", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == {"employee_id": "E1007", "earned": 8.0, "sick": 0.0, "casual": 1.0}


def test_unknown_employee_is_404() -> None:
    assert client().get("/employees/E9999/leave-balance", headers=AUTH).status_code == 404


def test_probation_flags_use_company_date() -> None:
    c = client()
    on = c.get("/employees/E1003", headers=AUTH).json()
    assert on["on_probation"] is True and on["probation_ends_on"] == "2027-08-15"
    off = c.get("/employees/E1001", headers=AUTH).json()
    assert off["on_probation"] is False and off["as_of"] == "2027-06-14"


def test_holidays_by_city_case_insensitive() -> None:
    r = client().get("/holidays", params={"city": "chennai", "year": 2027}, headers=AUTH)
    body = r.json()
    assert r.status_code == 200 and body["city"] == "Chennai" and len(body["holidays"]) == 10


def test_holidays_unknown_city_or_year_is_404() -> None:
    c = client()
    assert (
        c.get("/holidays", params={"city": "Pune", "year": 2027}, headers=AUTH).status_code == 404
    )
    assert (
        c.get("/holidays", params={"city": "Chennai", "year": 2031}, headers=AUTH).status_code
        == 404
    )


def test_failure_rate_one_always_503() -> None:
    r = client(failure_rate=1.0).get("/employees/E1001/leave-balance", headers=AUTH)
    assert r.status_code == 503


def test_add_months_clamps_day() -> None:
    from datetime import date

    assert add_months(date(2027, 8, 31), 6) == date(2028, 2, 29)
    assert add_months(date(2026, 8, 31), 6) == date(2027, 2, 28)
    assert add_months(date(2027, 7, 14), 6) == date(2028, 1, 14)

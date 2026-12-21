"""Typed client for the HR API with retries, timeouts and auth.

Failure policy:

* 502/503/504, timeouts and connection errors are *transient*: retry with exponential
  backoff (0.5 s, 1 s, 2 s by default), then raise :class:`HRUnavailable`.
* 401/403 mean the token is wrong: raise :class:`HRAuthError` immediately. Retrying
  cannot fix a bad credential and only hammers the server.
* 404 means the thing does not exist: raise :class:`EmployeeNotFound` or
  :class:`CalendarNotFound` immediately.
* Anything else unexpected raises :class:`HRError` without retrying.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({502, 503, 504})


class HRError(Exception):
    """Base class for every HR client error."""


class HRAuthError(HRError):
    """The HR API rejected our credentials (401/403). Not retried."""


class HRUnavailable(HRError):
    """The HR API kept failing with transient errors after all retries."""


class HRNotFound(HRError):
    """The requested resource does not exist (404). Not retried."""


class EmployeeNotFound(HRNotFound):
    """No employee with that ID."""


class CalendarNotFound(HRNotFound):
    """No holiday calendar for that city/year."""


@dataclass(frozen=True)
class LeaveBalance:
    employee_id: str
    earned: float
    sick: float
    casual: float


@dataclass(frozen=True)
class EmployeeProfile:
    employee_id: str
    name: str
    city: str
    grade: str
    joined_on: date
    probation_ends_on: date
    on_probation: bool
    as_of: date


@dataclass(frozen=True)
class Holiday:
    date: date
    name: str


class HRClient:
    """Synchronous HR API client. One instance can be reused for many calls."""

    def __init__(
        self,
        base_url: str,
        token: str,
        max_retries: int = 3,
        timeout_s: float = 2.0,
        backoff_base_s: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not token:
            raise HRAuthError("HR API token is empty; set HR_API_TOKEN")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=httpx.Timeout(timeout_s),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> HRClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def backoff_delays(self) -> list[float]:
        """The waits between attempts: base, 2*base, 4*base, ..."""
        return [self.backoff_base_s * (2**i) for i in range(self.max_retries)]

    def _get(
        self,
        path: str,
        not_found: type[HRNotFound],
        params: dict[str, str | int] | None = None,
    ) -> Any:
        delays = self.backoff_delays()
        last_problem = "no attempt made"
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.get(path, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_problem = f"{type(exc).__name__}: {exc}"
            else:
                status = response.status_code
                if status in (401, 403):
                    raise HRAuthError(f"HR API rejected the token ({status})")
                if status == 404:
                    raise not_found(_detail(response))
                if status in RETRYABLE_STATUS:
                    last_problem = f"HTTP {status}"
                elif response.is_success:
                    return response.json()
                else:
                    raise HRError(f"Unexpected HTTP {status} from HR API: {_detail(response)}")
            if attempt < self.max_retries:
                delay = delays[attempt]
                logger.warning(
                    "HR API %s failed (%s); retry %d/%d in %.1fs",
                    path,
                    last_problem,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                self._sleep(delay)
        raise HRUnavailable(
            f"HR API {path} still failing after {self.max_retries} retries ({last_problem})"
        )

    def get_leave_balance(self, employee_id: str) -> LeaveBalance:
        data = self._get(f"/employees/{employee_id}/leave-balance", EmployeeNotFound)
        return LeaveBalance(
            employee_id=str(data["employee_id"]),
            earned=float(data["earned"]),
            sick=float(data["sick"]),
            casual=float(data["casual"]),
        )

    def get_employee(self, employee_id: str) -> EmployeeProfile:
        data = self._get(f"/employees/{employee_id}", EmployeeNotFound)
        return EmployeeProfile(
            employee_id=str(data["employee_id"]),
            name=str(data["name"]),
            city=str(data["city"]),
            grade=str(data["grade"]),
            joined_on=date.fromisoformat(data["joined_on"]),
            probation_ends_on=date.fromisoformat(data["probation_ends_on"]),
            on_probation=bool(data["on_probation"]),
            as_of=date.fromisoformat(data["as_of"]),
        )

    def get_holidays(self, city: str, year: int) -> list[Holiday]:
        data = self._get("/holidays", CalendarNotFound, params={"city": city, "year": year})
        return [
            Holiday(date=date.fromisoformat(h["date"]), name=str(h["name"]))
            for h in data["holidays"]
        ]


def _detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(body, dict) and "detail" in body:
        return str(body["detail"])
    return str(body)[:200]

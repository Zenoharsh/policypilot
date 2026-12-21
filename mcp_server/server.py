"""MCP server exposing the HR API as tools for the agent.

Every tool returns a JSON object. Failures come back as data the model can act on
(``{"error": "...", "message": "..."}``), never as stack traces. The HR token comes from
the ``HR_API_TOKEN`` environment variable and is never hard-coded or returned.

Run over stdio: ``python -m mcp_server.server``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import asdict
from functools import lru_cache
from typing import Any, TypeVar

import anyio
from mcp.server.fastmcp import FastMCP

from common.settings import SUPPORTED_CITIES, env
from mcp_server.hr_client import (
    CalendarNotFound,
    EmployeeNotFound,
    HRAuthError,
    HRClient,
    HRError,
    HRUnavailable,
)

logger = logging.getLogger(__name__)

mcp = FastMCP("policypilot-hr", log_level="WARNING")

T = TypeVar("T")


@lru_cache(maxsize=1)
def get_client() -> HRClient:
    return HRClient(
        base_url=env("HR_API_URL", "http://127.0.0.1:8001"),
        token=env("HR_API_TOKEN", ""),
        max_retries=int(env("HR_MAX_RETRIES", "3")),
        timeout_s=float(env("HR_TIMEOUT_S", "2.0")),
    )


def error(code: str, message: str) -> dict[str, Any]:
    return {"error": code, "message": message}


def normalise_employee_id(raw: str) -> str | None:
    """Accept 'e1004', ' E1004 ' etc. Return None if it does not look like an ID."""
    candidate = raw.strip().upper()
    if len(candidate) == 5 and candidate[0] == "E" and candidate[1:].isdigit():
        return candidate
    return None


async def _call(fn: Callable[[], T]) -> T:
    # The client is synchronous (it sleeps between retries), so keep it off the event loop.
    return await anyio.to_thread.run_sync(fn)


async def _guarded(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return await _call(fn)
    except EmployeeNotFound as exc:
        return error("not_found", f"{exc}. Ask the user to check their employee ID.")
    except CalendarNotFound as exc:
        return error("not_found", f"{exc}.")
    except HRUnavailable:
        return error(
            "unavailable",
            "The HR system is down after 3 retries. Tell the user to try again later.",
        )
    except HRAuthError:
        logger.error("HR API rejected the service token; check HR_API_TOKEN")
        return error(
            "auth_error",
            "PolicyPilot could not authenticate with the HR system. Hand this to HR support.",
        )
    except HRError as exc:
        logger.exception("Unexpected HR API error")
        return error("hr_error", f"The HR system returned an unexpected error: {exc}")


@mcp.tool()
async def get_leave_balance(employee_id: str) -> dict[str, Any]:
    """Return the current leave balance in days (earned, sick, casual) for an employee ID
    like 'E1004'. Returns {"error", "message"} if the ID is unknown or HR is down."""
    emp_id = normalise_employee_id(employee_id)
    if emp_id is None:
        return error("invalid_input", f"'{employee_id}' is not an employee ID like 'E1004'.")
    return await _guarded(lambda: asdict(get_client().get_leave_balance(emp_id)))


@mcp.tool()
async def get_employee_profile(employee_id: str) -> dict[str, Any]:
    """Return an employee's city, grade, joining date and whether they are on probation.
    Use it to check eligibility rules. Returns {"error", "message"} on failure."""
    emp_id = normalise_employee_id(employee_id)
    if emp_id is None:
        return error("invalid_input", f"'{employee_id}' is not an employee ID like 'E1004'.")

    def fetch() -> dict[str, Any]:
        profile = asdict(get_client().get_employee(emp_id))
        return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in profile.items()}

    return await _guarded(fetch)


@mcp.tool()
async def get_holidays(city: str, year: int) -> dict[str, Any]:
    """Return the fixed public holidays for an office city (Bengaluru, Hyderabad, Chennai)
    and year, as {"city", "year", "holidays": [{"date", "name"}]}."""
    canonical = {c.lower(): c for c in SUPPORTED_CITIES}.get(city.strip().lower())
    if canonical is None:
        return error(
            "invalid_input",
            f"Acme has no office in '{city}'. Offices: {', '.join(SUPPORTED_CITIES)}.",
        )

    def fetch() -> dict[str, Any]:
        holidays = get_client().get_holidays(canonical, year)
        return {
            "city": canonical,
            "year": year,
            "holidays": [{"date": h.date.isoformat(), "name": h.name} for h in holidays],
        }

    return await _guarded(fetch)


def main() -> None:
    # Logs go to stderr (stdout carries MCP messages). WARNING keeps retry notices only.
    logging.basicConfig(level=logging.WARNING)
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()

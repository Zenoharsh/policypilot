"""End to end over real MCP: a live fake HR API + the MCP server spawned over stdio."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from agent.tools import mcp_tool_caller
from hr_api.app import create_app

TOKEN = "integration-token"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


@pytest.fixture(scope="module")
def hr_api_url() -> Iterator[str]:
    port = _free_port()
    app = create_app(token=TOKEN, failure_rate=0.0, slow_rate=0.0)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health", timeout=0.2).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield url
    server.should_exit = True
    thread.join(timeout=5)


async def test_tools_over_stdio(hr_api_url: str) -> None:
    env = {"HR_API_URL": hr_api_url, "HR_API_TOKEN": TOKEN}
    async with mcp_tool_caller(extra_env=env) as tools:
        assert set(tools.tools) == {"get_leave_balance", "get_employee_profile", "get_holidays"}

        balance = await tools.call("get_leave_balance", {"employee_id": "E1007"})
        assert balance == {"employee_id": "E1007", "earned": 8.0, "sick": 0.0, "casual": 1.0}

        profile = await tools.call("get_employee_profile", {"employee_id": "E1003"})
        assert profile["on_probation"] is True and profile["grade"] == "G2"

        missing = await tools.call("get_leave_balance", {"employee_id": "E9999"})
        assert missing["error"] == "not_found"

        holidays = await tools.call("get_holidays", {"city": "Hyderabad", "year": 2027})
        assert "Telangana Formation Day" in {h["name"] for h in holidays["holidays"]}


async def test_wrong_token_is_reported_as_auth_error(hr_api_url: str) -> None:
    env = {"HR_API_URL": hr_api_url, "HR_API_TOKEN": "wrong"}
    async with mcp_tool_caller(extra_env=env) as tools:
        result = await tools.call("get_leave_balance", {"employee_id": "E1001"})
        assert result["error"] == "auth_error"

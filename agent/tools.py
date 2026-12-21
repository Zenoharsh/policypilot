"""Connects the agent to the HR tools over MCP (stdio), via langchain-mcp-adapters.

The agent never imports the HR client directly: it spawns ``mcp_server.server`` and talks
to it over the Model Context Protocol, exactly as any other MCP client would.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Protocol

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StdioConnection
from langchain_mcp_adapters.tools import load_mcp_tools

from common.settings import REPO_ROOT

# Only these variables reach the tool server; LLM API keys stay with the agent.
FORWARDED_ENV = (
    "PATH",
    "HOME",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "SYSTEMROOT",
    "HR_API_URL",
    "HR_API_TOKEN",
    "HR_MAX_RETRIES",
    "HR_TIMEOUT_S",
    "ACME_TODAY",
)


class ToolCaller(Protocol):
    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...


def stdio_connection(extra_env: dict[str, str] | None = None) -> StdioConnection:
    env = {k: v for k, v in os.environ.items() if k in FORWARDED_ENV}
    env.update(extra_env or {})
    return {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "mcp_server.server"],
        "env": env,
        "cwd": str(REPO_ROOT),
    }


def tool_output_to_dict(output: Any) -> dict[str, Any]:
    """Normalise what a LangChain MCP tool returns into the tool's JSON object."""
    if isinstance(output, ToolMessage):
        artifact = output.artifact
        structured = artifact.get("structured_content") if isinstance(artifact, dict) else None
        if isinstance(structured, dict):
            return structured
        if output.status == "error":
            return {"error": "tool_failed", "message": _text(output.content)}
        output = output.content
    text = _text(output)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"error": "tool_failed", "message": text[:500]}
    return parsed if isinstance(parsed, dict) else {"result": parsed}


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return str(content)


class MCPToolCaller:
    def __init__(self, tools: list[BaseTool]) -> None:
        self.tools = {t.name: t for t in tools}

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        tool = self.tools.get(name)
        if tool is None:
            return {"error": "tool_failed", "message": f"MCP server has no tool {name!r}"}
        try:
            output = await tool.ainvoke(
                {"type": "tool_call", "id": uuid.uuid4().hex, "name": name, "args": args}
            )
        except Exception as exc:  # transport failures must not crash the graph
            return {"error": "tool_failed", "message": f"{type(exc).__name__}: {exc}"}
        return tool_output_to_dict(output)


@asynccontextmanager
async def mcp_tool_caller(extra_env: dict[str, str] | None = None) -> AsyncIterator[MCPToolCaller]:
    """Start the HR MCP server once and keep one session open for many calls."""
    client = MultiServerMCPClient({"hr": stdio_connection(extra_env)})
    async with client.session("hr") as session:
        tools = await load_mcp_tools(session)
        yield MCPToolCaller(tools)

"""Test doubles: a scripted LLM, an in-memory retriever and a fake MCP tool caller."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from agent.schemas import Classification, DraftAnswer
from rag.retriever import RetrievedChunk

Responder = Callable[[list[Any]], Any]


class _Structured:
    def __init__(self, respond: Responder, calls: list[tuple[str, list[Any]]], name: str) -> None:
        self._respond = respond
        self._calls = calls
        self._name = name

    async def ainvoke(self, messages: list[Any]) -> Any:
        self._calls.append((self._name, messages))
        result = self._respond(messages)
        if isinstance(result, Exception):
            raise result
        return result


class FakeLLM:
    """Returns scripted structured outputs. Pass an object, a dict, an Exception or a
    callable(messages) for each schema."""

    def __init__(
        self,
        classification: Classification | dict[str, Any] | Exception | Responder,
        answer: DraftAnswer | dict[str, Any] | Exception | Responder | None = None,
    ) -> None:
        self.responses: dict[type[BaseModel], Any] = {
            Classification: classification,
            DraftAnswer: answer
            if answer is not None
            else DraftAnswer(answer="ok", citations=[], confidence=0.9),
        }
        self.calls: list[tuple[str, list[Any]]] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _Structured:
        response = self.responses[schema]
        if callable(response) and not isinstance(response, (BaseModel, Exception)):
            respond: Responder = response
        else:

            def respond(_messages: list[Any]) -> Any:
                return response

        return _Structured(respond, self.calls, schema.__name__)

    def prompt_text(self, schema_name: str) -> str:
        """All message contents sent for ``schema_name``, joined (for assertions)."""
        return "\n".join(
            str(m.content) for name, msgs in self.calls if name == schema_name for m in msgs
        )


@dataclass
class FakeRetriever:
    chunks: list[RetrievedChunk] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)

    def search(self, query: str, k: int = 4) -> Sequence[RetrievedChunk]:
        self.queries.append(query)
        return self.chunks[:k]


@dataclass
class FakeTools:
    responses: dict[str, dict[str, Any]] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, args))
        return self.responses.get(name, {"error": "tool_failed", "message": "no fake response"})


def chunk(clause_id: str, text: str = "policy text", score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        clause_id=clause_id, clause_ids=(clause_id,), source="leave.md", text=text, score=score
    )

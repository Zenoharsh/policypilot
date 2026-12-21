"""Structured outputs the LLM must return."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent.state import Intent


class Classification(BaseModel):
    """How to route an employee's HR question."""

    intent: Intent = Field(
        description=(
            "policy: a question about company rules or policies. "
            "personal_balance: about the asker's OWN leave balance or whether THEY can take "
            "leave now. holiday: about public holidays or the holiday calendar of an office. "
            "out_of_scope: anything else (not an HR policy question, or a request to perform an "
            "action such as approving, booking or changing something)."
        )
    )
    city: str | None = Field(
        default=None,
        description="Office city named in the question (Bengaluru, Hyderabad or Chennai), "
        "else null.",
    )
    year: int | None = Field(default=None, description="Year named in the question, else null.")


class DraftAnswer(BaseModel):
    """The answer to show the employee."""

    answer: str = Field(description="A short, direct answer in plain English.")
    citations: list[str] = Field(
        default_factory=list,
        description="Clause IDs (like LEAVE-3.2) from the context that support the answer.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="0-1: how fully the context supports the answer. Below 0.6 means hand off.",
    )

"""Pydantic schemas for the Agentic RAG Research Assistant."""

from typing import Any, Literal
from pydantic import BaseModel, Field

SourceType = Literal["vector_db", "web_search", "sql_db"]


class SubQuestion(BaseModel):
    """A single atomic sub-question routed to a specific data source."""

    id: str = Field(description="Short identifier like 'sq_1'")
    question: str = Field(description="Focused sub-question to answer")
    source: SourceType = Field(
        description="Which tool/source should answer this sub-question"
    )
    reasoning: str = Field(
        description="Brief explanation of why this source was chosen"
    )


class PlanOutput(BaseModel):
    """Structured output from the planner/router node."""

    sub_questions: list[SubQuestion] = Field(
        description="Ordered list of 1 to 4 sub-questions needed to answer the user query"
    )


class EvidenceItem(BaseModel):
    """A single piece of retrieved evidence with source metadata and citation."""

    sub_question_id: str
    source: SourceType
    query_used: str
    content: str
    citation: str = Field(description="Human-readable source reference (e.g. filename, URL, or SQL table)")
    metadata: dict[str, Any] = Field(default_factory=dict)


class GradeResult(BaseModel):
    """Structured output from the evidence grader node."""

    is_sufficient: bool = Field(
        description="True if the retrieved evidence is relevant and sufficient to answer the sub-question"
    )
    reasoning: str = Field(
        description="Why the evidence is sufficient or what is missing"
    )
    rewritten_query: str | None = Field(
        default=None,
        description="If insufficient, a better search query or SQL hint to retrieve missing info",
    )


class TraceStep(BaseModel):
    """One recorded step in the agent's execution trace."""

    step_number: int
    node: str
    summary: str
    tokens_used: int = 0
    cost_usd: float = 0.0
    duration_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class BudgetStatus(BaseModel):
    """Tracks resource usage and guardrail limits for a single query."""

    steps_used: int = 0
    max_steps: int = 8
    tokens_used: int = 0
    max_tokens: int = 30000
    cost_usd: float = 0.0
    max_cost_usd: float = 0.05
    budget_exceeded: bool = False
    stop_reason: str | None = None


class ResearchResult(BaseModel):
    """Final output returned by the Agentic RAG pipeline."""

    question: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    budget: BudgetStatus = Field(default_factory=BudgetStatus)
    total_retries: int = 0
    total_latency_ms: float = 0.0

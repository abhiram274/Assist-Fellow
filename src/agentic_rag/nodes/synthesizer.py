"""Synthesizer node: combines all retrieved evidence into a cited answer."""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from agentic_rag.llm import extract_tokens_and_cost, get_llm
from agentic_rag.schemas import BudgetStatus, EvidenceItem, SubQuestion


class SynthesisOutput(BaseModel):
    """Structured final answer with citations."""

    answer: str = Field(
        description="Clear, factual answer combining the evidence with inline [1], [2] citation markers"
    )
    citations: list[str] = Field(
        description="Ordered list of actual source names/URLs referenced (e.g. 'vendor_policy.md (chunk 0)', 'sqlite://company.db'), NOT bare numbers like '1'"
    )


SYNTHESIS_SYSTEM_PROMPT = """You are a senior research assistant for NovaCloud AI.
Synthesize a clear, accurate, concise answer to the user's question using ONLY the provided evidence.

Rules:
- Cite sources inline using [1], [2], etc., matching the evidence index or citation list.
- List the unique citations you used in `citations`.
- If any part of the question could not be answered due to missing evidence or budget limits, state that clearly instead of guessing.
"""


def synthesize_answer(
    question: str,
    sub_questions: list[SubQuestion],
    evidence: list[EvidenceItem],
    budget: BudgetStatus | None = None,
    llm=None,
) -> tuple[SynthesisOutput, int, float]:
    """Synthesize final answer and citations from gathered evidence."""
    if not evidence:
        return (
            SynthesisOutput(
                answer="No evidence was retrieved to answer this question.",
                citations=[],
            ),
            0,
            0.0,
        )

    plan_text = "\n".join(
        f"- {sq.id} ({sq.source}): {sq.question}" for sq in sub_questions
    )
    evidence_text = "\n\n".join(
        f"[{i+1}] ({item.source} | {item.citation}) for {item.sub_question_id}:\n{item.content}"
        for i, item in enumerate(evidence)
    )
    budget_note = ""
    if budget and budget.budget_exceeded:
        budget_note = f"\n\nNOTE: Execution stopped early due to guardrail: {budget.stop_reason}"

    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(SynthesisOutput, include_raw=True)
    res = structured_llm.invoke(
        [
            SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Original Question: {question}\n\n"
                    f"Research Plan:\n{plan_text}\n\n"
                    f"Collected Evidence:\n{evidence_text}"
                    f"{budget_note}"
                )
            ),
        ]
    )
    parsed: SynthesisOutput = res["parsed"]
    tokens, cost = extract_tokens_and_cost(res.get("raw"))
    return parsed, tokens, cost

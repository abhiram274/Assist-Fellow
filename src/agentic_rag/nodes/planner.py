"""Planner & Router node: splits a complex question into routed sub-questions."""

from langchain_core.messages import HumanMessage, SystemMessage
from agentic_rag.llm import extract_tokens_and_cost, get_llm
from agentic_rag.schemas import PlanOutput
from agentic_rag.tools.sql_tool import get_schema_summary

PLANNER_SYSTEM_PROMPT = """You are a research planner for NovaCloud AI.
Your job is to decompose a user's question into 1 to 4 atomic sub-questions and route each to the best data source.

Available data sources:
1. `vector_db`: Internal NovaCloud AI markdown documents (architecture notes, SLA targets, vendor/cloud spend policies, incident postmortems).
2. `sql_db`: Structured SQLite database with live operational metrics. Schema:
{schema}
3. `web_search`: Live external web search (public API pricing, external benchmarks, recent news outside NovaCloud's internal docs).

Rules:
- If the question is simple and needs only one source, return 1 sub-question.
- If the question is multi-hop (e.g., comparing internal DB metrics against internal policy docs or external web info), split it into separate sub-questions so each source can be queried cleanly.
- Keep sub-questions specific and self-contained.
"""


def plan_and_route(
    question: str, llm=None, schema_summary: str | None = None
) -> tuple[PlanOutput, int, float]:
    """Decompose a question into routed sub-questions and return (PlanOutput, tokens, cost)."""
    model = llm or get_llm(temperature=0.0)
    schema = schema_summary or get_schema_summary()

    structured_llm = model.with_structured_output(PlanOutput, include_raw=True)
    result = structured_llm.invoke(
        [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT.format(schema=schema)),
            HumanMessage(content=question),
        ]
    )

    parsed: PlanOutput = result["parsed"]
    raw_msg = result.get("raw")
    tokens, cost = extract_tokens_and_cost(raw_msg)
    return parsed, tokens, cost

"""Retriever node: executes vector_db, web_search, or text-to-SQL retrieval."""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from agentic_rag.llm import extract_tokens_and_cost, get_llm
from agentic_rag.schemas import EvidenceItem, SubQuestion
from agentic_rag.tools.sql_tool import execute_readonly_sql, get_schema_summary
from agentic_rag.tools.vector_store import search_documents
from agentic_rag.tools.web_search import search_web


class SQLQueryOutput(BaseModel):
    """Structured SQL generation output."""

    sql: str = Field(description="A valid SQLite SELECT query to answer the sub-question")


SQL_GEN_PROMPT = """You are a SQLite expert for NovaCloud AI.
Convert the user's question into a single read-only SQLite SELECT query using ONLY the tables and columns in this schema:

{schema}

Rules:
- Output only a valid SELECT query (no markdown fences, no INSERT/UPDATE/DELETE).
- Use aggregate functions (SUM, MAX, AVG, COUNT) when appropriate.
"""


def retrieve_for_subquestion(
    sub_question: SubQuestion,
    query_override: str | None = None,
    llm=None,
) -> tuple[list[EvidenceItem], int, float]:
    """Retrieve evidence for a sub-question from its routed source."""
    active_query = query_override or sub_question.question

    if sub_question.source == "vector_db":
        items = search_documents(active_query, sub_question_id=sub_question.id, top_k=3)
        return items, 0, 0.0

    if sub_question.source == "web_search":
        items = search_web(active_query, sub_question_id=sub_question.id, max_results=3)
        return items, 0, 0.0

    if sub_question.source == "sql_db":
        model = llm or get_llm(temperature=0.0)
        schema = get_schema_summary()
        structured_llm = model.with_structured_output(SQLQueryOutput, include_raw=True)
        res = structured_llm.invoke(
            [
                SystemMessage(content=SQL_GEN_PROMPT.format(schema=schema)),
                HumanMessage(content=active_query),
            ]
        )
        sql_query = res["parsed"].sql
        tokens, cost = extract_tokens_and_cost(res.get("raw"))

        try:
            items = execute_readonly_sql(sql_query, sub_question_id=sub_question.id)
        except Exception as exc:
            items = [
                EvidenceItem(
                    sub_question_id=sub_question.id,
                    source="sql_db",
                    query_used=sql_query,
                    content=f"SQL execution error: {exc}",
                    citation="sqlite://error",
                    metadata={"error": str(exc)},
                )
            ]
        return items, tokens, cost

    raise ValueError(f"Unsupported source: {sub_question.source}")

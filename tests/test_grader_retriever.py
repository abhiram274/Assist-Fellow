"""Unit tests for retriever and grader nodes."""

from types import SimpleNamespace
from agentic_rag.nodes.grader import grade_evidence
from agentic_rag.nodes.retriever import retrieve_for_subquestion
from agentic_rag.schemas import EvidenceItem, GradeResult, SubQuestion


class FakeSQLStructuredLLM:
    def invoke(self, messages):
        return {
            "parsed": SimpleNamespace(
                sql="SELECT region, SUM(monthly_cost_usd) AS total_cost FROM deployments GROUP BY region ORDER BY total_cost DESC"
            ),
            "raw": SimpleNamespace(
                usage_metadata={"input_tokens": 120, "output_tokens": 25, "total_tokens": 145}
            ),
        }


class FakeSQLLLM:
    def with_structured_output(self, schema, include_raw=True):
        return FakeSQLStructuredLLM()


class FakeGradeStructuredLLM:
    def __init__(self, sufficient: bool):
        self.sufficient = sufficient

    def invoke(self, messages):
        parsed = GradeResult(
            is_sufficient=self.sufficient,
            reasoning="Sufficient" if self.sufficient else "Missing latency threshold",
            rewritten_query=None if self.sufficient else "NovaCloud Tier-1 SLA p99 latency ms",
        )
        raw = SimpleNamespace(
            usage_metadata={"input_tokens": 100, "output_tokens": 30, "total_tokens": 130}
        )
        return {"parsed": parsed, "raw": raw}


class FakeGradeLLM:
    def __init__(self, sufficient: bool):
        self.sufficient = sufficient

    def with_structured_output(self, schema, include_raw=True):
        return FakeGradeStructuredLLM(self.sufficient)


def test_retrieve_sql_subquestion():
    sq = SubQuestion(
        id="sq_1",
        question="Which region has the highest total monthly deployment cost?",
        source="sql_db",
        reasoning="Stored in deployments table",
    )
    items, tokens, cost = retrieve_for_subquestion(sq, llm=FakeSQLLLM())
    assert len(items) == 1
    assert "us-east" in items[0].content
    assert tokens == 145
    assert cost > 0


def test_grade_evidence_triggers_rewrite():
    sq = SubQuestion(
        id="sq_2",
        question="What is the SLA p99 latency target?",
        source="vector_db",
        reasoning="In architecture notes",
    )
    weak_item = EvidenceItem(
        sub_question_id="sq_2",
        source="vector_db",
        query_used="SLA",
        content="NovaCloud runs in three regions.",
        citation="q3_architecture_notes.md (chunk 0)",
    )
    grade, tokens, _ = grade_evidence(sq, [weak_item], llm=FakeGradeLLM(sufficient=False))
    assert grade.is_sufficient is False
    assert grade.rewritten_query is not None
    assert tokens == 130

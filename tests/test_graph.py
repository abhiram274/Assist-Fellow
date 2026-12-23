"""End-to-end graph tests with mocked LLM (verifying routing, retries, and budget limits)."""

from types import SimpleNamespace
from agentic_rag.graph import run_agentic_rag
from agentic_rag.nodes.retriever import SQLQueryOutput
from agentic_rag.nodes.synthesizer import SynthesisOutput
from agentic_rag.schemas import GradeResult, PlanOutput, SubQuestion


class SequenceFakeLLM:
    """Fake LLM that returns deterministic outputs for Plan -> SQL -> Grade -> Synthesize."""

    def __init__(self, fail_first_grade: bool = True):
        self.fail_first_grade = fail_first_grade
        self.grade_calls = 0

    def with_structured_output(self, schema, include_raw=True):
        parent = self

        class Runner:
            def invoke(self, messages):
                raw = SimpleNamespace(
                    usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140}
                )
                if schema is PlanOutput:
                    parsed = PlanOutput(
                        sub_questions=[
                            SubQuestion(
                                id="sq_1",
                                question="Which region has the highest monthly deployment cost?",
                                source="sql_db",
                                reasoning="Deployments table has monthly costs.",
                            ),
                            SubQuestion(
                                id="sq_2",
                                question="What is the us-east monthly spend cap?",
                                source="vector_db",
                                reasoning="Policy doc has regional caps.",
                            ),
                        ]
                    )
                elif schema is SQLQueryOutput:
                    parsed = SQLQueryOutput(
                        sql="SELECT region, SUM(monthly_cost_usd) AS total FROM deployments GROUP BY region ORDER BY total DESC"
                    )
                elif schema is GradeResult:
                    parent.grade_calls += 1
                    if parent.fail_first_grade and parent.grade_calls == 2:
                        parsed = GradeResult(
                            is_sufficient=False,
                            reasoning="Need exact us-east monthly spend cap",
                            rewritten_query="us-east max monthly infrastructure cap vendor_policy",
                        )
                    else:
                        parsed = GradeResult(
                            is_sufficient=True,
                            reasoning="Evidence answers the sub-question.",
                            rewritten_query=None,
                        )
                elif schema is SynthesisOutput:
                    parsed = SynthesisOutput(
                        answer="us-east has the highest monthly cost at $14,500 [1], which is within its $15,000 cap [2].",
                        citations=["sqlite://company.db", "vendor_policy.md (chunk 0)"],
                    )
                else:
                    raise ValueError(f"Unexpected schema: {schema}")
                return {"parsed": parsed, "raw": raw}

        return Runner()


def test_agentic_rag_with_retry():
    result = run_agentic_rag(
        "Which region has the highest deployment cost and does it exceed its cap?",
        llm=SequenceFakeLLM(fail_first_grade=True),
        max_steps=12,
    )
    assert result.total_retries == 1
    assert len(result.sub_questions) == 2
    assert len(result.trace) >= 6
    assert "14,500" in result.answer
    assert result.budget.budget_exceeded is False


def test_agentic_rag_respects_max_steps_guardrail():
    result = run_agentic_rag(
        "Which region has the highest deployment cost?",
        llm=SequenceFakeLLM(fail_first_grade=False),
        max_steps=2,
    )
    assert result.budget.budget_exceeded is True
    assert "max_steps" in (result.budget.stop_reason or "")

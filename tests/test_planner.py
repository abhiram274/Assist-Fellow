"""Unit tests for the planner & router node (mocked LLM for offline CI)."""

from types import SimpleNamespace
from agentic_rag.nodes.planner import plan_and_route
from agentic_rag.schemas import PlanOutput, SubQuestion


class FakeStructuredLLM:
    def invoke(self, messages):
        parsed = PlanOutput(
            sub_questions=[
                SubQuestion(
                    id="sq_1",
                    question="Which region has the highest monthly deployment cost in deployments?",
                    source="sql_db",
                    reasoning="Monthly cost per region is stored in the SQLite deployments table.",
                ),
                SubQuestion(
                    id="sq_2",
                    question="What are NovaCloud's regional monthly spend caps in vendor_policy.md?",
                    source="vector_db",
                    reasoning="Spend caps and compliance rules are documented in internal policy docs.",
                ),
            ]
        )
        raw = SimpleNamespace(
            usage_metadata={"input_tokens": 250, "output_tokens": 80, "total_tokens": 330}
        )
        return {"parsed": parsed, "raw": raw}


class FakeLLM:
    def with_structured_output(self, schema, include_raw=True):
        return FakeStructuredLLM()


def test_plan_and_route_multihop():
    plan, tokens, cost = plan_and_route(
        "Which region has the highest deployment cost and does it violate our spend cap?",
        llm=FakeLLM(),
        schema_summary="Table deployments(service_name, region, monthly_cost_usd)",
    )
    assert len(plan.sub_questions) == 2
    assert plan.sub_questions[0].source == "sql_db"
    assert plan.sub_questions[1].source == "vector_db"
    assert tokens == 330
    assert cost > 0

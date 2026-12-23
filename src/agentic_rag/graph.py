"""LangGraph state machine for the Agentic RAG Research Assistant."""

import time
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from agentic_rag.config import settings
from agentic_rag.nodes.grader import grade_evidence
from agentic_rag.nodes.planner import plan_and_route
from agentic_rag.nodes.retriever import retrieve_for_subquestion
from agentic_rag.nodes.synthesizer import synthesize_answer
from agentic_rag.schemas import (
    BudgetStatus,
    EvidenceItem,
    ResearchResult,
    SubQuestion,
    TraceStep,
)


class AgentState(TypedDict):
    question: str
    sub_questions: list[SubQuestion]
    current_idx: int
    current_query: str | None
    retry_count: int
    total_retries: int
    latest_evidence: list[EvidenceItem]
    evidence: list[EvidenceItem]
    trace: list[TraceStep]
    budget: BudgetStatus
    answer: str
    citations: list[str]
    start_time: float


def _record_step(
    state: AgentState,
    node: str,
    summary: str,
    tokens: int,
    cost: float,
    duration_ms: float,
    details: dict | None = None,
) -> tuple[list[TraceStep], BudgetStatus]:
    """Append a TraceStep and update BudgetStatus guardrails."""
    budget = state["budget"].model_copy()
    budget.steps_used += 1
    budget.tokens_used += tokens
    budget.cost_usd = round(budget.cost_usd + cost, 6)

    if budget.steps_used >= budget.max_steps:
        budget.budget_exceeded = True
        budget.stop_reason = f"Reached max_steps ({budget.max_steps})"
    elif budget.tokens_used >= budget.max_tokens:
        budget.budget_exceeded = True
        budget.stop_reason = f"Reached max_tokens ({budget.max_tokens})"
    elif budget.cost_usd >= budget.max_cost_usd:
        budget.budget_exceeded = True
        budget.stop_reason = f"Reached max_cost_usd (${budget.max_cost_usd:.4f})"

    step = TraceStep(
        step_number=budget.steps_used,
        node=node,
        summary=summary,
        tokens_used=tokens,
        cost_usd=cost,
        duration_ms=round(duration_ms, 2),
        details=details or {},
    )
    return state["trace"] + [step], budget


def build_graph(llm=None):
    """Build and compile the Agentic RAG LangGraph."""

    def plan_node(state: AgentState) -> dict:
        t0 = time.perf_counter()
        plan, tokens, cost = plan_and_route(state["question"], llm=llm)
        dt = (time.perf_counter() - t0) * 1000
        routes = ", ".join(f"{sq.id}->{sq.source}" for sq in plan.sub_questions)
        trace, budget = _record_step(
            state,
            node="plan",
            summary=f"Decomposed into {len(plan.sub_questions)} sub-question(s): {routes}",
            tokens=tokens,
            cost=cost,
            duration_ms=dt,
            details={"sub_questions": [sq.model_dump() for sq in plan.sub_questions]},
        )
        return {
            "sub_questions": plan.sub_questions,
            "current_idx": 0,
            "current_query": None,
            "retry_count": 0,
            "trace": trace,
            "budget": budget,
        }

    def retrieve_node(state: AgentState) -> dict:
        t0 = time.perf_counter()
        sq = state["sub_questions"][state["current_idx"]]
        query = state["current_query"] or sq.question
        items, tokens, cost = retrieve_for_subquestion(sq, query_override=query, llm=llm)
        dt = (time.perf_counter() - t0) * 1000
        trace, budget = _record_step(
            state,
            node="retrieve",
            summary=f"[{sq.id} | {sq.source}] Retrieved {len(items)} item(s)",
            tokens=tokens,
            cost=cost,
            duration_ms=dt,
            details={"query": query, "citations": [i.citation for i in items]},
        )
        return {
            "latest_evidence": items,
            "evidence": state["evidence"] + items,
            "trace": trace,
            "budget": budget,
        }

    def grade_node(state: AgentState) -> dict:
        t0 = time.perf_counter()
        sq = state["sub_questions"][state["current_idx"]]
        grade, tokens, cost = grade_evidence(sq, state["latest_evidence"], llm=llm)
        dt = (time.perf_counter() - t0) * 1000

        can_retry = (
            not grade.is_sufficient
            and state["retry_count"] < settings.max_retries_per_subquery
            and not state["budget"].budget_exceeded
        )

        if can_retry:
            next_idx = state["current_idx"]
            next_retry = state["retry_count"] + 1
            total_retries = state["total_retries"] + 1
            next_query = grade.rewritten_query or sq.question
            summary = f"[{sq.id}] Weak evidence -> retry #{next_retry} with: {next_query}"
        else:
            next_idx = state["current_idx"] + 1
            next_retry = 0
            total_retries = state["total_retries"]
            next_query = None
            status_label = "Sufficient" if grade.is_sufficient else "Max retries reached"
            summary = f"[{sq.id}] {status_label}: {grade.reasoning[:80]}"

        trace, budget = _record_step(
            state,
            node="grade",
            summary=summary,
            tokens=tokens,
            cost=cost,
            duration_ms=dt,
            details=grade.model_dump(),
        )
        return {
            "current_idx": next_idx,
            "retry_count": next_retry,
            "total_retries": total_retries,
            "current_query": next_query,
            "trace": trace,
            "budget": budget,
        }

    def synthesize_node(state: AgentState) -> dict:
        t0 = time.perf_counter()
        out, tokens, cost = synthesize_answer(
            state["question"],
            state["sub_questions"],
            state["evidence"],
            budget=state["budget"],
            llm=llm,
        )
        dt = (time.perf_counter() - t0) * 1000
        trace, budget = _record_step(
            state,
            node="synthesize",
            summary=f"Synthesized answer with {len(out.citations)} citation(s)",
            tokens=tokens,
            cost=cost,
            duration_ms=dt,
        )
        return {
            "answer": out.answer,
            "citations": out.citations,
            "trace": trace,
            "budget": budget,
        }

    def route_after_plan(state: AgentState) -> str:
        if state["budget"].budget_exceeded or not state["sub_questions"]:
            return "synthesize"
        return "retrieve"

    def route_after_retrieve(state: AgentState) -> str:
        if state["budget"].budget_exceeded:
            return "synthesize"
        return "grade"

    def route_after_grade(state: AgentState) -> str:
        if state["budget"].budget_exceeded:
            return "synthesize"
        if state["current_idx"] < len(state["sub_questions"]):
            return "retrieve"
        return "synthesize"

    workflow = StateGraph(AgentState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade", grade_node)
    workflow.add_node("synthesize", synthesize_node)

    workflow.add_edge(START, "plan")
    workflow.add_conditional_edges("plan", route_after_plan)
    workflow.add_conditional_edges("retrieve", route_after_retrieve)
    workflow.add_conditional_edges("grade", route_after_grade)
    workflow.add_edge("synthesize", END)

    return workflow.compile()


def run_agentic_rag(
    question: str,
    llm=None,
    max_steps: int | None = None,
    max_tokens: int | None = None,
    max_cost_usd: float | None = None,
) -> ResearchResult:
    """Execute the full Agentic RAG pipeline and return a ResearchResult."""
    t0 = time.perf_counter()
    graph = build_graph(llm=llm)

    initial_state: AgentState = {
        "question": question,
        "sub_questions": [],
        "current_idx": 0,
        "current_query": None,
        "retry_count": 0,
        "total_retries": 0,
        "latest_evidence": [],
        "evidence": [],
        "trace": [],
        "budget": BudgetStatus(
            max_steps=max_steps if max_steps is not None else settings.max_steps,
            max_tokens=max_tokens if max_tokens is not None else settings.max_tokens_per_query,
            max_cost_usd=max_cost_usd if max_cost_usd is not None else settings.max_cost_usd_per_query,
        ),
        "answer": "",
        "citations": [],
        "start_time": t0,
    }

    final_state = graph.invoke(initial_state)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    return ResearchResult(
        question=question,
        answer=final_state["answer"],
        citations=final_state["citations"],
        sub_questions=final_state["sub_questions"],
        evidence=final_state["evidence"],
        trace=final_state["trace"],
        budget=final_state["budget"],
        total_retries=final_state["total_retries"],
        total_latency_ms=total_ms,
    )

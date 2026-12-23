"""Simple single-pass RAG baseline for comparison against Agentic RAG."""

import time
from agentic_rag.nodes.synthesizer import synthesize_answer
from agentic_rag.schemas import BudgetStatus, ResearchResult, SubQuestion, TraceStep
from agentic_rag.tools.vector_store import search_documents


def run_baseline_rag(question: str, llm=None) -> ResearchResult:
    """Single-pass RAG: one vector DB lookup + one synthesis call (no routing or retries)."""
    t0 = time.perf_counter()

    t_ret = time.perf_counter()
    evidence = search_documents(question, sub_question_id="baseline", top_k=3)
    dt_ret = (time.perf_counter() - t_ret) * 1000

    sq = SubQuestion(
        id="baseline",
        question=question,
        source="vector_db",
        reasoning="Single-pass baseline always queries vector_db.",
    )

    t_syn = time.perf_counter()
    out, tokens, cost = synthesize_answer(question, [sq], evidence, llm=llm)
    dt_syn = (time.perf_counter() - t_syn) * 1000

    trace = [
        TraceStep(
            step_number=1,
            node="baseline_retrieve",
            summary=f"Single-pass vector_db lookup ({len(evidence)} chunks)",
            duration_ms=round(dt_ret, 2),
        ),
        TraceStep(
            step_number=2,
            node="baseline_synthesize",
            summary=f"Synthesized answer with {len(out.citations)} citation(s)",
            tokens_used=tokens,
            cost_usd=cost,
            duration_ms=round(dt_syn, 2),
        ),
    ]

    return ResearchResult(
        question=question,
        answer=out.answer,
        citations=out.citations,
        sub_questions=[sq],
        evidence=evidence,
        trace=trace,
        budget=BudgetStatus(
            steps_used=2,
            max_steps=2,
            tokens_used=tokens,
            cost_usd=cost,
        ),
        total_retries=0,
        total_latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )

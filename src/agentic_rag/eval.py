"""Evaluation suite comparing Agentic RAG vs. Single-Pass RAG Baseline."""

from dataclasses import dataclass
from rich.console import Console
from rich.table import Table
from agentic_rag.baseline import run_baseline_rag
from agentic_rag.data_seed import seed_all
from agentic_rag.graph import run_agentic_rag
from agentic_rag.tools.vector_store import index_documents


@dataclass
class EvalCase:
    name: str
    question: str
    is_multihop: bool
    expected_keywords: list[str]


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        name="Single-hop: SLA Target",
        question="What is NovaCloud AI's Tier-1 p99 latency SLA target?",
        is_multihop=False,
        expected_keywords=["120"],
    ),
    EvalCase(
        name="Multi-hop: Cost vs Cap",
        question="Which NovaCloud region has the highest total monthly deployment cost in our database, and does it exceed that region's monthly spend cap in our vendor policy?",
        is_multihop=True,
        expected_keywords=["us-east", "14,500", "15,000"],
    ),
    EvalCase(
        name="Multi-hop: Degraded Service & Root Cause",
        question="Which service in eu-west currently has degraded status in our database, what is its p99 latency, and what caused the October outage in that region?",
        is_multihop=True,
        expected_keywords=["inference-api", "145", "vector"],
    ),
    EvalCase(
        name="Multi-hop: Vendor Spend & Approval",
        question="What is our annual contract cost for Google Gemini in the database, and is it an approved model provider in our vendor policy?",
        is_multihop=True,
        expected_keywords=["48,000", "approved"],
    ),
]


def _score_answer(answer: str, expected_keywords: list[str]) -> bool:
    normalized = answer.lower().replace("$", "").replace(",", "")
    return all(kw.lower().replace(",", "") in normalized for kw in expected_keywords)


def run_evaluation(console: Console | None = None) -> None:
    """Run all eval cases on both Baseline RAG and Agentic RAG and print metrics."""
    console = console or Console()
    seed_all()
    index_documents()

    base_pass = 0
    agent_pass = 0
    base_mh_pass = 0
    agent_mh_pass = 0
    mh_total = sum(1 for c in EVAL_CASES if c.is_multihop)

    base_steps, agent_steps = [], []
    base_lat, agent_lat = [], []
    base_cost, agent_cost = 0.0, 0.0
    agent_retries = 0

    detail_table = Table(title="Per-Question Comparison: Baseline vs. Agentic RAG")
    detail_table.add_column("Case", style="cyan")
    detail_table.add_column("Baseline", justify="center")
    detail_table.add_column("Agentic", justify="center")
    detail_table.add_column("Agent Steps", justify="right")
    detail_table.add_column("Retries", justify="right")
    detail_table.add_column("Agent Cost ($)", justify="right")

    for case in EVAL_CASES:
        b_res = run_baseline_rag(case.question)
        a_res = run_agentic_rag(case.question)

        b_ok = _score_answer(b_res.answer, case.expected_keywords)
        a_ok = _score_answer(a_res.answer, case.expected_keywords)

        base_pass += int(b_ok)
        agent_pass += int(a_ok)
        if case.is_multihop:
            base_mh_pass += int(b_ok)
            agent_mh_pass += int(a_ok)

        base_steps.append(len(b_res.trace))
        agent_steps.append(len(a_res.trace))
        base_lat.append(b_res.total_latency_ms)
        agent_lat.append(a_res.total_latency_ms)
        base_cost += b_res.budget.cost_usd
        agent_cost += a_res.budget.cost_usd
        agent_retries += a_res.total_retries

        detail_table.add_row(
            case.name,
            "[green]PASS[/]" if b_ok else "[red]FAIL[/]",
            "[green]PASS[/]" if a_ok else "[red]FAIL[/]",
            str(len(a_res.trace)),
            str(a_res.total_retries),
            f"${a_res.budget.cost_usd:.5f}",
        )

    console.print(detail_table)

    summary = Table(title="Benchmark Summary")
    summary.add_column("Metric", style="bold")
    summary.add_column("Single-Pass Baseline", justify="right")
    summary.add_column("Agentic RAG", justify="right")

    summary.add_row(
        "Overall Accuracy",
        f"{base_pass}/{len(EVAL_CASES)} ({100*base_pass/len(EVAL_CASES):.0f}%)",
        f"{agent_pass}/{len(EVAL_CASES)} ({100*agent_pass/len(EVAL_CASES):.0f}%)",
    )
    summary.add_row(
        "Multi-Hop Accuracy",
        f"{base_mh_pass}/{mh_total} ({100*base_mh_pass/mh_total:.0f}%)",
        f"{agent_mh_pass}/{mh_total} ({100*agent_mh_pass/mh_total:.0f}%)",
    )
    summary.add_row(
        "Avg Steps / Question",
        f"{sum(base_steps)/len(base_steps):.1f}",
        f"{sum(agent_steps)/len(agent_steps):.1f}",
    )
    summary.add_row("Total Retrieval Retries", "0", str(agent_retries))
    summary.add_row(
        "Avg Latency (ms)",
        f"{sum(base_lat)/len(base_lat):.0f} ms",
        f"{sum(agent_lat)/len(agent_lat):.0f} ms",
    )
    summary.add_row("Total Estimated Cost", f"${base_cost:.5f}", f"${agent_cost:.5f}")

    console.print(summary)


if __name__ == "__main__":
    run_evaluation()

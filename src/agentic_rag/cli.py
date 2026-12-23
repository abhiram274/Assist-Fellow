"""Rich CLI for running queries with a live trace viewer or running the benchmark."""

import argparse
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from agentic_rag.data_seed import seed_all
from agentic_rag.eval import run_evaluation
from agentic_rag.graph import run_agentic_rag
from agentic_rag.schemas import ResearchResult
from agentic_rag.tools.vector_store import index_documents


def print_result(result: ResearchResult, console: Console) -> None:
    """Display the agent's plan, execution trace, cited answer, and budget."""
    plan_lines = "\n".join(
        f"• [bold]{sq.id}[/bold] ([cyan]{sq.source}[/cyan]): {sq.question}\n  [dim]{sq.reasoning}[/dim]"
        for sq in result.sub_questions
    )
    console.print(Panel(plan_lines or "No plan generated", title="1. Agent Plan & Routing"))

    trace_table = Table(title="2. Execution Trace")
    trace_table.add_column("Step", justify="right", style="cyan")
    trace_table.add_column("Node", style="magenta")
    trace_table.add_column("Summary")
    trace_table.add_column("Tokens", justify="right")
    trace_table.add_column("Cost ($)", justify="right")
    trace_table.add_column("Time", justify="right")

    for step in result.trace:
        trace_table.add_row(
            str(step.step_number),
            step.node,
            step.summary.replace("[", r"\["),
            str(step.tokens_used),
            f"${step.cost_usd:.5f}",
            f"{step.duration_ms:.0f} ms",
        )
    console.print(trace_table)

    citations_text = "\n".join(f"[{i+1}] {c}" for i, c in enumerate(result.citations))
    answer_body = f"{result.answer}\n\n[bold]Citations:[/bold]\n{citations_text}"
    console.print(Panel(answer_body, title="3. Final Answer", border_style="green"))

    b = result.budget
    status = f"[red]STOPPED: {b.stop_reason}[/]" if b.budget_exceeded else "[green]OK[/]"
    console.print(
        f"[bold]Budget & Metrics:[/bold] Steps {b.steps_used}/{b.max_steps} | "
        f"Retries: {result.total_retries} | Tokens: {b.tokens_used}/{b.max_tokens} | "
        f"Cost: ${b.cost_usd:.5f}/${b.max_cost_usd:.4f} | Latency: {result.total_latency_ms:.0f} ms | {status}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Research Assistant CLI")
    parser.add_argument("question", nargs="?", help="Research question to ask the agent")
    parser.add_argument("--eval", action="store_true", help="Run baseline vs agentic evaluation")
    parser.add_argument("--seed", action="store_true", help="Re-seed sample docs and SQLite DB")
    args = parser.parse_args()

    console = Console()
    if args.seed:
        seed_all()
        chunks = index_documents()
        console.print(f"[green]Seeded sample data and indexed {chunks} document chunks.[/]")
        if not args.question and not args.eval:
            return

    if args.eval:
        run_evaluation(console=console)
        return

    question = args.question or (
        "Which NovaCloud region has the highest total monthly deployment cost in our database, "
        "and does it exceed that region's monthly spend cap?"
    )
    seed_all()
    index_documents()
    result = run_agentic_rag(question)
    print_result(result, console)


if __name__ == "__main__":
    main()

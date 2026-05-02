"""
cli.py — Command-line interface for testing the Agentic RAG pipeline
         without the Streamlit UI.

Usage:
    python cli.py
    python cli.py --query "What are the parental leave policies?"
    python cli.py --rebuild    # Force ChromaDB rebuild
"""
from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from rich import print as rprint

console = Console()


def run_query(query: str, rebuild: bool = False) -> None:
    from rag.knowledge_base import KnowledgeBase
    from orchestrator import OrchestratorAgent

    console.print(Rule("[bold cyan]Agentic RAG Pipeline[/bold cyan]"))

    with console.status("[bold green]Initialising knowledge base…[/bold green]"):
        kb = KnowledgeBase()
        kb.initialise(force_rebuild=rebuild)
        stats = kb.collection_stats()

    console.print(
        f"[dim]KB: {stats.get('knowledge_base', {}).get('count', 0)} chunks · "
        f"External: {stats.get('external_docs', {}).get('count', 0)} chunks[/dim]"
    )
    console.print()

    orch = OrchestratorAgent(kb)

    console.print(f"[bold]Query:[/bold] {query}")
    console.print()

    with console.status("[bold yellow]Running pipeline…[/bold yellow]"):
        result = orch.run(query)

    console.print(Rule("[green]Results[/green]"))

    # ── Metrics ────────────────────────────────────────────────────────────────
    t = Table(show_header=False, box=None, padding=(0, 1))
    coverage = result.ranking.coverage_score if result.ranking else 0
    accepted = len(result.ranking.accepted_chunks()) if result.ranking else 0
    t.add_row("[dim]Duration[/dim]",    f"{result.total_duration_ms/1000:.1f}s")
    t.add_row("[dim]Iterations[/dim]",  str(result.iterations))
    t.add_row("[dim]Chunks used[/dim]", str(accepted))
    t.add_row("[dim]Coverage[/dim]",    f"{coverage:.0%}")
    console.print(t)
    console.print()

    # ── Query Refinement ───────────────────────────────────────────────────────
    if result.refinement:
        console.print(Panel(
            f"[bold]Refined:[/bold] {result.refinement.refined_query}\n"
            f"[bold]Domain:[/bold]  {result.refinement.domain}  "
            f"[bold]Intent:[/bold]  {result.refinement.intent}\n"
            f"[bold]Sub-queries:[/bold] {result.refinement.sub_queries}",
            title="[cyan]Query Refinement Agent[/cyan]",
            border_style="cyan",
        ))

    # ── Ranking ────────────────────────────────────────────────────────────────
    if result.ranking:
        console.print(Panel(
            f"[bold]Coverage:[/bold] {result.ranking.coverage_score:.2f} — {result.ranking.coverage_assessment}\n"
            f"[bold]Missing:[/bold] {result.ranking.missing_aspects}\n"
            f"[bold]Contradictions:[/bold] {result.ranking.contradictions_found}",
            title="[yellow]Relevance Ranking Agent[/yellow]",
            border_style="yellow",
        ))

    # ── Enrichment ─────────────────────────────────────────────────────────────
    if result.enrichment:
        console.print(Panel(
            result.enrichment.enrichment_summary,
            title="[magenta]Tool Enrichment Agent[/magenta]",
            border_style="magenta",
        ))

    # ── Answer ─────────────────────────────────────────────────────────────────
    console.print(Panel(
        result.final_answer,
        title="[bold green]Final Answer[/bold green]",
        border_style="green",
        padding=(1, 2),
    ))

    # ── Compliance ─────────────────────────────────────────────────────────────
    if result.compliance_flags:
        console.print("[bold orange1]⚠ Compliance Flags:[/bold orange1]")
        for flag in result.compliance_flags:
            console.print(f"  [{flag['regulation']}] {flag['note']}")

    # ── Trace ──────────────────────────────────────────────────────────────────
    console.print()
    console.print(Rule("[dim]Agent Trace[/dim]"))
    for step in result.trace:
        icon = "✓" if step.status == "completed" else "→" if step.status == "started" else "✗"
        duration = f" [{step.duration_ms:.0f}ms]" if step.duration_ms > 0 else ""
        color = "green" if step.status == "completed" else "blue" if step.status == "started" else "red"
        console.print(
            f"  [{color}]{icon} Step {step.step:02d}[/{color}] "
            f"[bold]{step.agent}[/bold]{duration}"
        )
        if step.detail:
            console.print(f"           [dim]{step.detail[:100]}[/dim]")


def interactive_mode() -> None:
    """Interactive REPL loop."""
    console.print(Panel(
        "[bold]Agentic RAG — Enterprise Knowledge Assistant[/bold]\n"
        "[dim]Type your query and press Enter. Type 'quit' to exit.[/dim]",
        border_style="cyan",
    ))

    from rag.knowledge_base import KnowledgeBase
    from orchestrator import OrchestratorAgent

    with console.status("Initialising…"):
        kb = KnowledgeBase()
        kb.initialise()
        orch = OrchestratorAgent(kb)

    console.print("[green]✓ System ready.[/green]\n")

    while True:
        try:
            query = console.input("[bold cyan]Query >[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye.[/dim]")
            break

        with console.status("Running pipeline…"):
            result = orch.run(query)

        console.print(Panel(
            result.final_answer,
            title="[bold green]Answer[/bold green]",
            border_style="green",
        ))

        coverage = result.ranking.coverage_score if result.ranking else 0
        console.print(
            f"[dim]Coverage: {coverage:.0%} | "
            f"Chunks: {len(result.ranking.accepted_chunks()) if result.ranking else 0} | "
            f"Duration: {result.total_duration_ms/1000:.1f}s[/dim]\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agentic RAG CLI")
    parser.add_argument("--query", "-q", type=str, help="Query to run")
    parser.add_argument("--rebuild", "-r", action="store_true", help="Force KB rebuild")
    args = parser.parse_args()

    if args.query:
        run_query(args.query, rebuild=args.rebuild)
    else:
        interactive_mode()

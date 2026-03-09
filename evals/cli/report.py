"""
evals.cli.report — Rich-powered terminal output for eval reports.

Renders two things:
  1. A table: one row per eval case, one column per metric
  2. A summary panel: suite name, model, pass rate, timestamp

Rich docs: https://rich.readthedocs.io/en/latest/
"""
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from evals.core.models import EvalReport

# A single shared console — using stderr=False means output goes to stdout
console = Console()


def _pass_fail(passed: bool) -> str:
    """Return a colour-coded Rich markup string for pass/fail."""
    return "[green]PASS[/green]" if passed else "[red]FAIL[/red]"


def _metric_cell(metric_name: str, score: float, passed: bool) -> str:
    """Format a single metric as 'name: 0.XX (PASS)' for a table cell."""
    status = _pass_fail(passed)
    return f"{metric_name}: {score:.2f} ({status})"


def print_report(report: EvalReport) -> None:
    """Print the full eval report to the terminal using Rich.

    Args:
        report: completed EvalReport from runner.run_suite()
    """
    # --- Header panel ---
    pass_pct = f"{report.pass_rate * 100:.1f}%"
    header_text = (
        f"[bold]Suite:[/bold] {report.suite_name}  "
        f"[bold]Model:[/bold] {report.model}  "
        f"[bold]Run at:[/bold] {report.run_at}"
    )
    console.print(Panel(header_text, title="[bold blue]LLM Eval Toolkit[/bold blue]", box=box.ROUNDED))

    # --- Results table ---
    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan")
    table.add_column("Case ID", style="dim", width=12)
    table.add_column("Metrics", min_width=50)
    table.add_column("Result", justify="center", width=8)

    for result in report.results:
        # Build the metrics cell — one line per metric
        metric_lines = [
            _metric_cell(m.metric, m.score, m.passed)
            for m in result.metrics
        ]
        metrics_text = "\n".join(metric_lines)

        table.add_row(
            result.case_id,
            metrics_text,
            _pass_fail(result.passed),
        )

    console.print(table)

    # --- Summary footer ---
    summary_colour = "green" if report.pass_rate >= 0.8 else "yellow" if report.pass_rate >= 0.5 else "red"
    summary = (
        f"[{summary_colour}][bold]{report.passed}/{report.total_cases} cases passed "
        f"({pass_pct})[/bold][/{summary_colour}]  "
        f"— {report.failed} failed"
    )
    console.print(Panel(summary, title="Summary", box=box.ROUNDED))

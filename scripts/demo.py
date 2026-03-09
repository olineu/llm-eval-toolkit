"""
Demo: run the example eval suite against gpt-4o-mini.
Requires OPENAI_API_KEY in .env

Usage:
    python scripts/demo.py
"""
import asyncio
import sys
import os

# Ensure the repo root is on the path so `evals` imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evals.core.runner import load_suite, run_suite
from evals.cli.report import print_report, console

SUITE_PATH = "evals/suites/example_suite.yaml"
MODEL = "gpt-4o-mini"


async def main():
    console.print(f"[bold]Loading suite:[/bold] {SUITE_PATH}")
    suite = load_suite(SUITE_PATH)

    console.print(f"[bold]Running {len(suite['cases'])} cases against:[/bold] {MODEL}\n")
    report = await run_suite(suite, model=MODEL)

    print_report(report)

    # Also show a raw JSON snippet for one result so Oliver can see the data shape
    console.print("\n[dim]--- Sample raw result (case 1) ---[/dim]")
    if report.results:
        first = report.results[0]
        console.print(f"  case_id:       {first.case_id}")
        console.print(f"  actual_output: {first.actual_output[:80]}...")
        console.print(f"  passed:        {first.passed}")
        for m in first.metrics:
            console.print(f"  [{m.metric}] score={m.score:.2f}  passed={m.passed}  reasoning={m.reasoning[:60]}")


if __name__ == "__main__":
    asyncio.run(main())

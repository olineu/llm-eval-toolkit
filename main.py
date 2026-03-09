"""
LLM Eval Toolkit CLI

Usage:
    python main.py run --suite evals/suites/example_suite.yaml --model gpt-4o-mini
    python main.py run --suite evals/suites/example_suite.yaml --model claude-3-haiku-20240307
    python main.py run --suite evals/suites/example_suite.yaml --model gpt-4o-mini --output reports/run.json
"""
import argparse
import asyncio
import logging
import os
import sys

from evals.core.runner import load_suite, run_suite, save_report
from evals.cli.report import print_report

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")


def cmd_run(args: argparse.Namespace) -> None:
    """Handle the `run` subcommand — load suite, run evals, print and optionally save report."""

    # Validate the suite file exists before doing any API work
    if not os.path.exists(args.suite):
        print(f"Error: suite file not found: {args.suite}", file=sys.stderr)
        sys.exit(1)

    suite = load_suite(args.suite)

    # Run the suite — this makes real API calls, so wrap in asyncio.run()
    report = asyncio.run(run_suite(suite, model=args.model))

    # Print the human-readable Rich report to the terminal
    print_report(report)

    # Optionally save the structured JSON report to disk
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        save_report(report, args.output)
        print(f"\nReport saved to: {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="llm-eval-toolkit",
        description="Composable LLM evaluation framework",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.required = True

    # --- `run` subcommand ---
    run_parser = subparsers.add_parser(
        "run",
        help="Run an eval suite against a model",
    )
    run_parser.add_argument(
        "--suite",
        required=True,
        help="Path to the YAML eval suite file (e.g. evals/suites/example_suite.yaml)",
    )
    run_parser.add_argument(
        "--model",
        required=True,
        help="OpenAI model name to use for generating outputs (e.g. gpt-4o-mini)",
    )
    run_parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the JSON report (e.g. reports/run.json)",
    )
    run_parser.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

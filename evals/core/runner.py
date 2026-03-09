"""
evals.core.runner — orchestration layer that loads suites and drives evaluation.

Flow:
  1. load_suite()    reads a YAML file → plain dict
  2. run_suite()     iterates cases, calls the model, runs each metric, builds EvalReport

All metric calls are awaited concurrently with asyncio.gather() for speed.
"""
import asyncio
import json
import logging
from datetime import datetime, timezone

import yaml
from openai import AsyncOpenAI

from evals.core.config import settings
from evals.core.models import EvalCase, EvalReport, EvalResult, MetricResult
from evals.metrics.exact_match import exact_match
from evals.metrics.llm_judge import llm_as_judge
from evals.metrics.rag import answer_relevance, faithfulness
from evals.metrics.semantic import semantic_similarity

logger = logging.getLogger(__name__)


def load_suite(path: str) -> dict:
    """Load a YAML eval suite file and return it as a plain dict.

    Args:
        path: path to the YAML suite file (relative to repo root or absolute)

    Returns:
        dict with keys: name, description, metrics, cases
    """
    with open(path, "r") as f:
        suite = yaml.safe_load(f)
    logger.info("Loaded suite '%s' with %d cases", suite["name"], len(suite["cases"]))
    return suite


async def _call_model(prompt: str, model: str) -> str:
    """Call an OpenAI chat model and return its text response.

    This is the step that generates the 'actual output' for each eval case.
    In a real system you might support multiple providers here.
    """
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,              # deterministic output for evals
    )
    return response.choices[0].message.content or ""


async def _run_metric(metric_config: dict, case: EvalCase, actual_output: str) -> MetricResult:
    """Dispatch to the correct metric function based on metric_config['name'].

    Args:
        metric_config: one entry from the suite's `metrics` list
        case:          the eval case being scored
        actual_output: what the model produced

    Returns:
        MetricResult with score, reasoning, and passed flag
    """
    name = metric_config["name"]
    threshold = metric_config.get("threshold", 0.8)

    if name == "exact_match":
        result = await exact_match(actual_output, case.expected_output)

    elif name == "semantic_similarity":
        result = await semantic_similarity(actual_output, case.expected_output, threshold=threshold)

    elif name == "llm_as_judge":
        rubric = metric_config.get("rubric", "Score 0-10: Is the response accurate and helpful?")
        result = await llm_as_judge(actual_output, case.expected_output, rubric=rubric)

    elif name == "faithfulness":
        result = await faithfulness(actual_output, case.context)

    elif name == "answer_relevance":
        result = await answer_relevance(case.input, actual_output)

    else:
        # Unknown metric — return a failing result rather than crashing the whole run
        logger.warning("Unknown metric '%s' — skipping", name)
        return MetricResult(metric=name, score=0.0, reasoning="Unknown metric", passed=False)

    # Apply the suite's threshold to determine pass/fail
    result.passed = result.score >= threshold
    return result


async def run_suite(suite: dict, model: str) -> EvalReport:
    """Run all cases in a suite through all configured metrics.

    Args:
        suite: parsed YAML suite dict (from load_suite)
        model: the OpenAI model name to use for generating actual outputs

    Returns:
        EvalReport with full results and summary statistics
    """
    suite_name = suite["name"]
    metrics_config = suite["metrics"]          # list of {name, threshold, ...}
    raw_cases = suite["cases"]

    results: list[EvalResult] = []

    for raw_case in raw_cases:
        case = EvalCase(**raw_case)
        logger.info("Running case '%s'", case.id)

        # Step 1: generate the model's actual output for this case
        actual_output = await _call_model(case.input, model)

        # Step 2: run all metrics concurrently against this case
        metric_tasks = [_run_metric(mc, case, actual_output) for mc in metrics_config]
        metric_results: list[MetricResult] = await asyncio.gather(*metric_tasks)

        # A case passes only if every metric passed
        case_passed = all(m.passed for m in metric_results)

        results.append(EvalResult(
            case_id=case.id,
            actual_output=actual_output,
            metrics=metric_results,
            passed=case_passed,
        ))

    # Build summary statistics
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    pass_rate = passed / total if total > 0 else 0.0

    return EvalReport(
        suite_name=suite_name,
        model=model,
        total_cases=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        results=results,
        run_at=datetime.now(timezone.utc).isoformat(),
    )


def save_report(report: EvalReport, output_path: str) -> None:
    """Persist the report as a JSON file.

    Args:
        report:      the completed EvalReport
        output_path: file path to write, e.g. "reports/run_001.json"
    """
    with open(output_path, "w") as f:
        json.dump(report.model_dump(), f, indent=2)
    logger.info("Report saved to %s", output_path)

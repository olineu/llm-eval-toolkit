"""
evals.core.models — Pydantic v2 data models for the eval framework.

Every piece of data in the system flows through these typed contracts:
  EvalCase     → input to the runner (question, ground truth, optional context)
  MetricResult → one metric's verdict on one case
  EvalResult   → all metrics for one case
  EvalReport   → final output: the complete run with summary stats
"""
from pydantic import BaseModel


class EvalCase(BaseModel):
    """A single test case in an eval suite."""

    id: str                         # unique identifier, e.g. "case_001"
    input: str                      # the prompt / question sent to the model
    expected_output: str            # ground truth — what the model should say
    context: list[str] = []         # retrieved chunks (for RAG-specific evals)
    metadata: dict = {}             # arbitrary extra data — model, temperature, tags, etc.


class MetricResult(BaseModel):
    """The result of running one metric against one eval case."""

    metric: str                     # metric name, e.g. "exact_match", "faithfulness"
    score: float                    # normalised score 0.0–1.0
    reasoning: str = ""             # LLM-as-judge explanation; empty for deterministic metrics
    passed: bool                    # True if score >= the suite's threshold for this metric


class EvalResult(BaseModel):
    """All metric results for a single eval case."""

    case_id: str
    actual_output: str              # what the model actually produced
    metrics: list[MetricResult]
    passed: bool                    # True only if every metric passed


class EvalReport(BaseModel):
    """The complete output of a suite run — persisted as JSON."""

    suite_name: str
    model: str                      # model used to generate actual outputs
    total_cases: int
    passed: int
    failed: int
    pass_rate: float                # passed / total_cases, 0.0–1.0
    results: list[EvalResult]
    run_at: str                     # ISO 8601 timestamp, e.g. "2024-01-15T10:30:00"

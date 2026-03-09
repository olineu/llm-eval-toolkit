"""
evals.metrics.exact_match — deterministic string comparison metric.

Two modes:
  strict:     strings must match character-for-character
  normalized: lowercase + strip whitespace before comparing (default)

Exact match is the cheapest metric — zero API calls, zero latency.
Use it whenever the expected output is a single word, number, or structured value.
"""
from evals.core.models import MetricResult


def _normalize(text: str) -> str:
    """Lowercase and strip leading/trailing whitespace."""
    return text.strip().lower()


async def exact_match(
    actual: str,
    expected: str,
    normalize: bool = True,
) -> MetricResult:
    """Score whether actual output matches the expected output exactly.

    Args:
        actual:    the model's response
        expected:  the ground truth answer
        normalize: if True, compare after lowercasing and stripping whitespace

    Returns:
        MetricResult with score 1.0 (match) or 0.0 (no match)
    """
    if normalize:
        matched = _normalize(actual) == _normalize(expected)
    else:
        matched = actual == expected

    score = 1.0 if matched else 0.0

    return MetricResult(
        metric="exact_match",
        score=score,
        reasoning="",           # deterministic — no LLM reasoning needed
        passed=matched,         # caller in runner.py will override with threshold check
    )

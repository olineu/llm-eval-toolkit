"""
evals.metrics.semantic — semantic similarity via OpenAI embeddings + cosine distance.

Flow:
  1. Embed both `actual` and `expected` using text-embedding-3-small
  2. Compute cosine similarity between the two vectors (numpy dot product)
  3. Return a MetricResult with the similarity score

Use this when exact match is too strict — e.g. the model says "Paris is the capital"
and the expected output is just "Paris". The meaning is right even if the words differ.

Cosine similarity ranges from 0.0 (unrelated) to 1.0 (identical direction).
A threshold of 0.85 is a reasonable default for factual Q&A.
"""
import numpy as np
from openai import AsyncOpenAI

from evals.core.config import settings
from evals.core.models import MetricResult


async def _embed(text: str) -> list[float]:
    """Return the embedding vector for a single piece of text."""
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.embeddings.create(
        model=settings.embedding_model,
        input=text,
    )
    return response.data[0].embedding


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors using numpy.

    cosine_similarity = (a · b) / (||a|| × ||b||)

    Returns a value in [-1.0, 1.0]. For normalised embedding vectors it's [0.0, 1.0].
    """
    vec_a = np.array(a)
    vec_b = np.array(b)
    dot = np.dot(vec_a, vec_b)
    norm = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


async def semantic_similarity(
    actual: str,
    expected: str,
    threshold: float = 0.85,
) -> MetricResult:
    """Score semantic similarity between actual and expected outputs.

    Args:
        actual:    the model's response
        expected:  the ground truth answer
        threshold: minimum cosine similarity to count as passed (default 0.85)

    Returns:
        MetricResult with cosine similarity as the score
    """
    # Embed both strings — these are two separate API calls
    actual_vec = await _embed(actual)
    expected_vec = await _embed(expected)

    score = _cosine_similarity(actual_vec, expected_vec)

    return MetricResult(
        metric="semantic_similarity",
        score=round(score, 4),
        reasoning=f"Cosine similarity: {score:.4f} (threshold: {threshold})",
        passed=score >= threshold,  # runner.py will re-apply threshold, but set a sensible default here
    )

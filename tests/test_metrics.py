"""
tests/test_metrics.py — unit tests for eval metric functions.

These tests run without hitting real APIs:
  - exact_match tests are fully deterministic (no mocking needed)
  - semantic_similarity tests mock the OpenAI embedding call
  - llm_as_judge tests mock the OpenAI chat completion call

Run with: pytest
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from evals.metrics.exact_match import exact_match
from evals.metrics.semantic import semantic_similarity
from evals.metrics.llm_judge import llm_as_judge, _parse_score
from evals.core.models import MetricResult


# ── exact_match ──────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_exact_match_identical():
    """Identical strings should score 1.0."""
    result = await exact_match("Paris", "Paris")
    assert result.score == 1.0
    assert result.passed is True
    assert result.metric == "exact_match"


@pytest.mark.asyncio
async def test_exact_match_normalized_pass():
    """Normalised mode should ignore case and leading/trailing whitespace."""
    result = await exact_match("  paris  ", "Paris", normalize=True)
    assert result.score == 1.0
    assert result.passed is True


@pytest.mark.asyncio
async def test_exact_match_normalized_fail_strict():
    """Same strings that pass normalized mode should fail strict mode."""
    result = await exact_match("paris", "Paris", normalize=False)
    assert result.score == 0.0
    assert result.passed is False


@pytest.mark.asyncio
async def test_exact_match_different_strings():
    """Completely different strings should score 0.0."""
    result = await exact_match("London", "Paris")
    assert result.score == 0.0
    assert result.passed is False


# ── semantic_similarity ───────────────────────────────────────────────────────

# A fake 1536-dimensional embedding vector
FAKE_VECTOR = [0.1] * 1536


@pytest.mark.asyncio
async def test_semantic_similarity_high_score():
    """When both embeddings are identical, cosine similarity should be 1.0."""
    with patch("evals.metrics.semantic.AsyncOpenAI") as MockOpenAI:
        # Set up the mock so _embed() returns FAKE_VECTOR for any input
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client

        mock_embedding = MagicMock()
        mock_embedding.embedding = FAKE_VECTOR
        mock_response = MagicMock()
        mock_response.data = [mock_embedding]
        mock_client.embeddings.create = AsyncMock(return_value=mock_response)

        result = await semantic_similarity("Paris", "Paris", threshold=0.85)

    assert result.metric == "semantic_similarity"
    assert result.score > 0.99        # identical vectors → cosine similarity ≈ 1.0
    assert result.passed is True


@pytest.mark.asyncio
async def test_semantic_similarity_below_threshold():
    """When similarity is below threshold, passed should be False."""
    low_score_vector_a = [1.0] + [0.0] * 1535    # points in one direction
    low_score_vector_b = [0.0, 1.0] + [0.0] * 1534  # points in another direction

    with patch("evals.metrics.semantic.AsyncOpenAI") as MockOpenAI:
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client

        mock_embedding_a = MagicMock()
        mock_embedding_a.embedding = low_score_vector_a
        mock_embedding_b = MagicMock()
        mock_embedding_b.embedding = low_score_vector_b

        mock_response_a = MagicMock()
        mock_response_a.data = [mock_embedding_a]
        mock_response_b = MagicMock()
        mock_response_b.data = [mock_embedding_b]

        # Return different vectors for the two calls
        mock_client.embeddings.create = AsyncMock(
            side_effect=[mock_response_a, mock_response_b]
        )

        result = await semantic_similarity("cat", "quantum physics", threshold=0.85)

    assert result.score < 0.85
    assert result.passed is False


# ── llm_as_judge helpers ──────────────────────────────────────────────────────

def test_parse_score_valid():
    """_parse_score should extract score and reasoning from well-formed output."""
    text = "Score: 8/10\nReasoning: The response is mostly correct."
    score, reasoning = _parse_score(text)
    assert score == 0.8
    assert "mostly correct" in reasoning


def test_parse_score_malformed():
    """_parse_score should return 0.0 when the format is wrong."""
    score, reasoning = _parse_score("I give it a thumbs up!")
    assert score == 0.0
    assert "Could not parse" in reasoning


def test_parse_score_clamps_to_range():
    """Scores outside 0–10 should be clamped."""
    score, _ = _parse_score("Score: 10/10\nReasoning: Perfect.")
    assert score == 1.0


# ── llm_as_judge (integration with mocked OpenAI) ─────────────────────────────

@pytest.mark.asyncio
async def test_llm_as_judge_returns_metric_result():
    """llm_as_judge should return a MetricResult with a valid score."""
    with patch("evals.metrics.llm_judge.AsyncOpenAI") as MockOpenAI:
        mock_client = MagicMock()
        MockOpenAI.return_value = mock_client

        mock_choice = MagicMock()
        mock_choice.message.content = "Score: 9/10\nReasoning: Accurate and concise."
        mock_client.chat.completions.create = AsyncMock(
            return_value=MagicMock(choices=[mock_choice])
        )

        result = await llm_as_judge(
            actual="Paris",
            expected="Paris",
            rubric="Score 0-10: Is the response accurate?",
        )

    assert isinstance(result, MetricResult)
    assert result.metric == "llm_as_judge"
    assert result.score == 0.9
    assert result.passed is True
    assert "Accurate and concise" in result.reasoning

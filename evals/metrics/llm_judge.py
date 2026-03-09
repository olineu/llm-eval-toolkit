"""
evals.metrics.llm_judge — use an LLM to score another LLM's output.

Pattern:
  1. Build a prompt containing: the rubric, the expected output, and the actual output
  2. Ask the judge model to respond in a structured format: "Score: X/10\nReasoning: ..."
  3. Parse the score with regex, normalise to 0.0–1.0
  4. Return MetricResult with the score and the judge's reasoning

Why LLM-as-judge?
  Exact match fails on paraphrases. Semantic similarity fails on factual errors that
  happen to be close in embedding space. LLM-as-judge can evaluate nuanced criteria
  like "is this response helpful?", "does it avoid harmful content?", or
  "does it follow the required format?".

Failure modes to know:
  - Positional bias: the judge often prefers whichever answer comes first
  - Self-preference: a model scores its own outputs higher
  - Verbosity bias: longer answers score higher regardless of quality
  - Calibration drift: scores shift depending on the examples in context
"""
import re

from openai import AsyncOpenAI

from evals.core.config import settings
from evals.core.models import MetricResult

# The prompt template sent to the judge model.
# {rubric}, {expected}, {actual} are filled in at call time.
JUDGE_PROMPT = """\
You are an impartial evaluator. Your task is to score an AI assistant's response.

Rubric:
{rubric}

Reference answer (ground truth):
{expected}

AI response to evaluate:
{actual}

Respond in exactly this format — nothing else:
Score: X/10
Reasoning: <one or two sentences explaining your score>
"""


def _parse_score(text: str) -> tuple[float, str]:
    """Extract the numeric score and reasoning from the judge's response.

    Expected format:
        Score: 7/10
        Reasoning: The response is mostly correct but misses one key detail.

    Returns:
        (score_0_to_1, reasoning_string)
    """
    # Match "Score: N/10" — N can be 0–10 including decimals like 7.5
    score_match = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", text, re.IGNORECASE)
    reasoning_match = re.search(r"Reasoning:\s*(.+)", text, re.IGNORECASE | re.DOTALL)

    if not score_match:
        # If the judge didn't follow the format, return a conservative failing score
        return 0.0, f"Could not parse score from judge response: {text[:200]}"

    raw_score = float(score_match.group(1))
    normalised = min(max(raw_score / 10.0, 0.0), 1.0)   # clamp to [0.0, 1.0]

    reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
    return normalised, reasoning


async def llm_as_judge(
    actual: str,
    expected: str,
    rubric: str,
    judge_model: str | None = None,
) -> MetricResult:
    """Score `actual` against `expected` using an LLM judge with a given rubric.

    Args:
        actual:      the model's response to evaluate
        expected:    the ground truth / reference answer
        rubric:      scoring criteria, e.g. "Score 0–10: Is the response factually accurate?"
        judge_model: override the default judge model from settings

    Returns:
        MetricResult with a 0.0–1.0 score and the judge's reasoning
    """
    model = judge_model or settings.judge_model
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    prompt = JUDGE_PROMPT.format(rubric=rubric, expected=expected, actual=actual)

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,          # deterministic scoring
    )

    judge_output = response.choices[0].message.content or ""
    score, reasoning = _parse_score(judge_output)

    return MetricResult(
        metric="llm_as_judge",
        score=score,
        reasoning=reasoning,
        passed=score >= 0.7,    # default threshold; runner.py overrides with suite config
    )

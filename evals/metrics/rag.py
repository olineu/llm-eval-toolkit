"""
evals.metrics.rag — RAG-specific evaluation metrics.

Both metrics use LLM-as-judge under the hood with rubrics designed specifically
for retrieval-augmented generation quality.

Faithfulness
  Does the answer only contain claims that are supported by the retrieved context?
  A score of 1.0 means every statement in the answer can be traced to the context.
  A score of 0.0 means the answer is entirely hallucinated.

Answer relevance
  Does the answer actually address the question that was asked?
  A response can be factually correct but answer a different question entirely.
"""
from openai import AsyncOpenAI

from evals.core.config import settings
from evals.core.models import MetricResult
from evals.metrics.llm_judge import _parse_score

# Rubric for faithfulness: the judge checks claims against the provided context
FAITHFULNESS_PROMPT = """\
You are an impartial evaluator assessing whether an AI response is faithful to the provided context.

Faithfulness means: every claim in the response must be supported by the context below.
A response that invents facts not in the context — even plausible ones — is not faithful.

Context (retrieved chunks):
{context}

AI response to evaluate:
{answer}

Score the faithfulness of the response from 0 to 10:
  10 = every statement is fully supported by the context
  5  = roughly half the statements are supported; the rest are hallucinated
  0  = the response is entirely unsupported or contradicts the context

Respond in exactly this format:
Score: X/10
Reasoning: <one or two sentences>
"""

# Rubric for answer relevance: the judge checks whether the question is actually answered
ANSWER_RELEVANCE_PROMPT = """\
You are an impartial evaluator assessing whether an AI response is relevant to the question asked.

Relevance means: the response directly addresses the question. A correct but off-topic
response scores low. An incomplete but on-topic response scores medium.

Question:
{question}

AI response to evaluate:
{answer}

Score the relevance of the response from 0 to 10:
  10 = the response directly and completely answers the question
  5  = the response is partially relevant or only addresses part of the question
  0  = the response does not address the question at all

Respond in exactly this format:
Score: X/10
Reasoning: <one or two sentences>
"""


async def faithfulness(answer: str, context: list[str]) -> MetricResult:
    """Score whether the answer is grounded in the provided context chunks.

    Args:
        answer:  the model's response
        context: list of retrieved text chunks the answer should be based on

    Returns:
        MetricResult with a faithfulness score 0.0–1.0
    """
    if not context:
        # No context provided — faithfulness is undefined; return a neutral score
        return MetricResult(
            metric="faithfulness",
            score=0.5,
            reasoning="No context provided — faithfulness cannot be measured",
            passed=False,
        )

    # Concatenate chunks with clear separators so the judge can see what was retrieved
    context_text = "\n---\n".join(context)
    prompt = FAITHFULNESS_PROMPT.format(context=context_text, answer=answer)

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=settings.judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    judge_output = response.choices[0].message.content or ""
    score, reasoning = _parse_score(judge_output)

    return MetricResult(
        metric="faithfulness",
        score=score,
        reasoning=reasoning,
        passed=score >= 0.7,        # runner.py overrides with suite threshold
    )


async def answer_relevance(question: str, answer: str) -> MetricResult:
    """Score whether the answer directly addresses the question.

    Args:
        question: the original user question
        answer:   the model's response

    Returns:
        MetricResult with a relevance score 0.0–1.0
    """
    prompt = ANSWER_RELEVANCE_PROMPT.format(question=question, answer=answer)

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=settings.judge_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    judge_output = response.choices[0].message.content or ""
    score, reasoning = _parse_score(judge_output)

    return MetricResult(
        metric="answer_relevance",
        score=score,
        reasoning=reasoning,
        passed=score >= 0.7,        # runner.py overrides with suite threshold
    )

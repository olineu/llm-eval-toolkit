"""
evals.metrics — individual metric implementations.

Each module exposes one primary async function:
  exact_match.py    → exact_match(actual, expected)
  semantic.py       → semantic_similarity(actual, expected, threshold)
  llm_judge.py      → llm_as_judge(actual, expected, rubric, judge_model)
  rag.py            → faithfulness(answer, context) / answer_relevance(question, answer)
"""

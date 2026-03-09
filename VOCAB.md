# Technical Vocabulary — LLM Eval Toolkit

A living reference. Add to this as you learn. Study it like flashcards.

---

## Eval fundamentals

| Term | Definition | Analogy |
|------|-----------|---------|
| **Eval** | A structured test that measures LLM output quality against a defined criterion | A unit test, but for language model behaviour |
| **Test case** | A single input + expected output pair used to measure a model | One row in a spreadsheet of "questions and right answers" |
| **Eval suite** | A collection of test cases grouped by topic or task, run together | A test file in pytest — a set of related tests |
| **Eval report** | The structured output of running a suite — scores, pass/fail, metadata | A test run summary: X/Y passed |
| **Ground truth** | The correct or reference answer a model's output is compared against | The answer key on an exam |
| **Expected output** | The value you want the model to produce — your ground truth | What the teacher wrote on the answer sheet |
| **Actual output** | What the model actually produced when given the input | What the student wrote |

---

## Metric types

| Term | Definition | When to use |
|------|-----------|-------------|
| **Exact match** | The actual output must be identical to the expected output (strict or normalised) | Structured outputs: dates, codes, single words |
| **Semantic similarity** | How close two pieces of text are in meaning, measured via embedding cosine similarity | Paraphrase-heavy tasks; when wording can vary |
| **LLM-as-judge** | Using an LLM to score another LLM's output against a rubric | Open-ended quality; nuanced criteria; when exact match fails |
| **Rubric** | A scoring criteria string passed to the judge LLM — tells it what to look for | The marking scheme on an essay question |
| **Scoring criteria** | The specific dimensions a rubric asks the judge to evaluate (accuracy, helpfulness, tone) | Sub-headings on a marking scheme |

---

## RAG-specific metrics

| Term | Definition | What a failure looks like |
|------|-----------|--------------------------|
| **Faithfulness** | Does the answer only contain claims that are supported by the retrieved context? | The model invents facts not in the context ("hallucination") |
| **Answer relevance** | Does the answer actually address the question that was asked? | The model gives a correct but off-topic response |
| **Context precision** | Of the chunks retrieved, what fraction were actually useful? | Retrieving 5 chunks but only 1 was relevant |
| **Context recall** | Of the information needed to answer, what fraction was in the retrieved context? | The right chunk was never retrieved at all |

---

## Statistical concepts

| Term | Definition |
|------|-----------|
| **Precision** | Of the items flagged as correct, what fraction actually were? (True positives / all positives predicted) |
| **Recall** | Of the items that were actually correct, what fraction did we find? (True positives / all actual positives) |
| **F1** | Harmonic mean of precision and recall — balances both. F1 = 2 × (P × R) / (P + R) |

---

## Embedding concepts

| Term | Definition |
|------|-----------|
| **Embedding** | A list of numbers representing the meaning of a piece of text |
| **Cosine similarity** | How "close" two vectors are in direction — 1.0 = identical meaning, 0 = unrelated |
| **Threshold** | The minimum score a metric must achieve to count as "passed" — e.g. cosine ≥ 0.85 |

---

## To add as you learn

- Calibration (are LLM judge scores reliable?)
- Inter-annotator agreement
- Prompt sensitivity (does a small change in the prompt change scores a lot?)
- Regression testing (did this eval score go down after a model upgrade?)

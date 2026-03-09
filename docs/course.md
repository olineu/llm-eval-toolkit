# LLM Eval Toolkit — Personal Course

> Your self-paced curriculum for this project.
> Goal: understand every file deeply enough to explain it in an FDE interview without notes.
> Approach: read → understand → modify → break → fix → explain out loud.

---

## The rule

**No moving to the next lesson until you can explain the current one out loud — without looking at the code.**

If you can't explain it, you haven't learned it yet. Go back.

---

## Lesson 1 — Why LLM eval matters (and why vibes don't scale)

**Concept to understand:**
"Looks good to me" is not a testing strategy. When you change a prompt, upgrade a model, or add a retrieval step, you need a way to know if the change made things better or worse — objectively, at scale. Evals are the answer.

**The basic flow:**
```
Eval case (input + expected output)
  → model generates actual output
  → metrics score actual vs expected
  → report: passed / failed / score
```

**Your task:**
1. Open `evals/suites/example_suite.yaml`
2. Read one case — what are the three fields? What is "expected_output" doing?
3. Open `evals/core/models.py` — find `EvalCase`. Does it match the YAML structure?
4. Write in your own words: what is the difference between an eval and a unit test?

**You've passed this lesson when you can answer:**
- What problem do evals solve that code tests don't?
- What is "ground truth" and where does it come from?
- Why does "it works on my 5 test prompts" not scale?

---

## Lesson 2 — Eval primitives: exact match and when it's enough

**Concept to understand:**
Exact match is the simplest possible metric: does the model's output equal the expected output, character for character? It sounds too simple — but it's perfect for structured outputs: "What is 2+2?" → "4". No LLM call, no embedding, no cost.

**Your task:**
1. Open `evals/metrics/exact_match.py`
2. Find `_normalize()` — what does it do? Why would you need it?
3. What does `exact_match("  Paris  ", "paris")` return? (try to reason through it before running)
4. Find a case in `example_suite.yaml` where exact match would always fail — why?

**You've passed this lesson when you can answer:**
- When is exact match the right metric? Give two real examples.
- What is the risk of using exact match for open-ended questions?
- What does `normalize=True` protect against?

---

## Lesson 3 — Semantic similarity: embeddings as a judge

**Concept to understand:**
Embedding similarity solves a key exact-match problem: the model might say "The French capital is Paris" when the expected output is "Paris". Meaning is right, wording is different. Cosine similarity between the embeddings of both strings will still score high.

**The analogy:** Two people standing in almost the same spot on a map — they're close even if their exact coordinates differ.

**Your task:**
1. Open `evals/metrics/semantic.py`
2. Find `_cosine_similarity()` — what does the formula do? What do `np.dot` and `np.linalg.norm` compute?
3. What does a cosine similarity of 1.0 mean? What about 0.0?
4. Why do we call `_embed()` twice in `semantic_similarity()`?

**You've passed this lesson when you can answer:**
- What is a vector? What does an embedding vector represent?
- Why does cosine similarity work better than Euclidean distance for text?
- What is the `threshold` parameter and who sets it?

---

## Lesson 4 — LLM-as-judge: the pattern, the prompts, the failure modes

**Concept to understand:**
Some criteria can't be measured by a formula. "Is this response helpful?", "Does it avoid harmful content?", "Does it follow the required tone?" You need another LLM to read the output and give a score. This is LLM-as-judge.

**Your task:**
1. Open `evals/metrics/llm_judge.py`
2. Find `JUDGE_PROMPT` — read it carefully. What are the three things it gives the judge?
3. Find `_parse_score()` — what does `re.search()` do here? What format is it looking for?
4. What happens if the judge doesn't follow the format? (look at the `if not score_match` branch)

**You've passed this lesson when you can answer:**
- What is "LLM-as-judge"? Why is it useful?
- Name two failure modes of LLM-as-judge (hint: they're documented in the file's docstring)
- Why do we use `temperature=0` when calling the judge model?

---

## Lesson 5 — RAG-specific evals: faithfulness and relevance

**Concept to understand:**
Generic evals measure output quality. RAG evals measure retrieval quality. Faithfulness asks: "did the model stay within the context, or did it hallucinate?" Answer relevance asks: "did the model actually answer the question?"

**Your task:**
1. Open `evals/metrics/rag.py`
2. Read `FAITHFULNESS_PROMPT` — what score would a hallucinated response get?
3. Find the `if not context` branch in `faithfulness()` — why does this edge case exist?
4. How does `faithfulness()` differ from `llm_as_judge()`? (hint: look at what's in the prompt)

**You've passed this lesson when you can answer:**
- What does "faithful" mean in the context of RAG?
- Can a response be faithful but irrelevant? Give an example.
- Why is faithfulness hard to measure without an LLM judge?

---

## Lesson 6 — The eval runner: how suites are loaded and executed

**Concept to understand:**
The runner is the orchestration layer — it reads a YAML suite, calls the model once per case, then runs all metrics concurrently against each case's output. `asyncio.gather()` is the key: it fires all metric tasks at once rather than waiting for each one.

**Your task:**
1. Open `evals/core/runner.py`
2. Find `load_suite()` — what does `yaml.safe_load()` return? What Python type is it?
3. In `run_suite()`, find the `asyncio.gather()` call — what does it do? What would happen if you used `await` one at a time instead?
4. Find where `result.passed = result.score >= threshold` is set — why does the runner do this rather than the metric function itself?

**You've passed this lesson when you can answer:**
- What is `asyncio.gather()`? How is it different from awaiting each task sequentially?
- What is the shape of data that `load_suite()` returns?
- Why does a case only pass if *every* metric passes?

---

## Lesson 7 — CLI and reporting: Rich, argparse, structured output

**Concept to understand:**
The CLI (`main.py`) is the user interface. argparse handles subcommands and flags. Rich turns a wall of numbers into a formatted table with colour-coded pass/fail. The JSON output is the machine-readable version — both are generated from the same `EvalReport` object.

**Your task:**
1. Open `main.py` — find the `subparsers` block. What is `set_defaults(func=cmd_run)` doing?
2. Open `evals/cli/report.py` — find `print_report()`. How does it build the table?
3. Find `_pass_fail()` — what does the Rich markup `[green]PASS[/green]` do?
4. In `cmd_run()`, why do we call `os.makedirs()` before `save_report()`?

**You've passed this lesson when you can answer:**
- What is argparse? How does it differ from hardcoding `sys.argv[1]`?
- What is Rich? Why use it instead of `print()`?
- What is `report.model_dump()` doing in `save_report()`? (it's a Pydantic method)

---

## Lesson 8 — Your first extension (write a new metric yourself)

**Task:** Add a `word_overlap` metric that scores how many words from the expected output appear in the actual output (intersection / expected word count).

```python
# Example:
expected = "Paris is the capital of France"
actual   = "The capital of France is Paris"
# All 6 words from expected appear in actual → score = 1.0
```

**Rules:**
- Do not ask Claude to write it
- Create the file at `evals/metrics/word_overlap.py`
- Add it to `_run_metric()` in `runner.py` with name `"word_overlap"`
- Write a test for it in `tests/test_metrics.py`

**When you're done:**
- Add `word_overlap` to `example_suite.yaml` and run the suite
- Explain: when would word_overlap score high but semantic_similarity score low?

---

## What comes after this course

Once you've completed all 8 lessons, the project has planned extensions you can build:

1. **Context precision and recall** — chunk-level RAG metrics (which retrieved chunks were useful?)
2. **Model comparison** — run the same suite against two models and diff the reports
3. **Prompt A/B testing** — compare two prompt templates on the same suite
4. **HTML report output** — richer report format alongside JSON
5. **LangSmith / Braintrust integration** — log eval runs to an external experiment tracker

Each of these is a real production feature and a separate learning milestone.

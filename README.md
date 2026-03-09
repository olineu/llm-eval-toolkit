# llm-eval-toolkit

> Eval-driven development for LLM systems — a practical framework.
> Built to show what LLM evaluation actually needs in production — not what tutorials show.

---

## Why most LLM eval setups fail

Most teams do this:

```
run prompt → read output → "looks good" → ship
```

That breaks in practice because:
- **Vibes don't scale** — what looks good to one reviewer fails in another context
- **No ground truth** — without expected outputs, you're flying blind
- **No regression tracking** — you don't know if a prompt change made things worse
- **No coverage** — your 5 manual test cases miss the 50 edge cases that matter

This project does it properly.

---

## Architecture

```
CLI (main.py)
  └─ load_suite (runner.py)        ← reads YAML eval suite
  └─ run_suite (runner.py)         ← orchestrates all cases
       ├─ exact_match.py           ← string comparison metric
       ├─ semantic.py              ← embedding cosine similarity
       ├─ llm_judge.py             ← LLM scores the output
       └─ rag.py                   ← faithfulness + relevance
  └─ print_report (report.py)      ← Rich table + summary JSON
```

**Metric types:**
- Exact match: deterministic, zero cost, best for structured outputs
- Semantic similarity: embedding-based, catches paraphrases and synonyms
- LLM-as-judge: flexible, expensive, handles nuanced criteria via rubric
- RAG metrics: faithfulness and answer relevance, both LLM-judge powered

---

## Stack

| Component | Choice | Why |
|---|---|---|
| CLI | argparse | No extra deps; straightforward subcommand pattern |
| Output | Rich | Beautiful terminal tables and colour-coded pass/fail |
| Validation | Pydantic v2 | Every eval case and result has a typed contract |
| LLM provider | OpenAI / Anthropic | Configurable; swap judge model in `.env` |
| Embeddings | OpenAI `text-embedding-3-small` | Cost-efficient, strong semantic signal |
| Similarity | numpy cosine | No heavy ML deps needed for cosine distance |
| Config | pydantic-settings | `.env` → typed Settings object, same pattern as production-rag |
| Suites | YAML | Declarative, readable, easy to version control |

---

## Getting started

```bash
# 1. Clone and install
git clone https://github.com/olineu/llm-eval-toolkit
cd llm-eval-toolkit
pip install -r requirements.txt

# 2. Configure
cp .env.template .env
# Add your OPENAI_API_KEY

# 3. Run the example suite
python main.py run --suite evals/suites/example_suite.yaml --model gpt-4o-mini

# 4. Try the demo script
python scripts/demo.py
```

---

## Run tests

```bash
pytest
```

---

## What's next (in progress)

- [ ] Context precision and context recall metrics (chunk-level scoring)
- [ ] Side-by-side model comparison: run the same suite against two models
- [ ] Prompt version comparison: A/B test two prompt templates
- [ ] HTML report output (alongside JSON)
- [ ] Async batch execution for large suites
- [ ] Integration with LangSmith / Braintrust for experiment tracking

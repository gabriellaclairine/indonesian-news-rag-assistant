# Indonesian News RAG Assistant

[![ci](https://github.com/gabriellaclairine/indonesian-news-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/gabriellaclairine/indonesian-news-rag-assistant/actions/workflows/ci.yml)

Ask questions in Indonesian about 1,000 Detik.com news articles (July to October 2025) and get an answer with numbered source citations. If the corpus does not contain the answer, the assistant says so instead of guessing.

**Live demo:** https://gabriella-news-rag.streamlit.app (free hosting: it may need a moment to wake up)

**Stack:** hybrid retrieval (BM25 + dense vectors in embedded Qdrant, fused with Reciprocal Rank Fusion) → cross-encoder reranker → LangGraph answer flow → FastAPI + a single-page UI → Docker. Works without any API key (extractive mode); with a key it writes the answer with an LLM and checks the citations.

## How an answer is produced

```
validate → retrieve → grade ──(best rerank score ≥ threshold)──────────────→ generate → verify → answer
                        │
                        ├─(borderline, first try)→ rewrite query → retrieve (once)
                        └─(weak)───────────────────────────────────────────→ abstain ("not found")
```

| Step | What it does |
|---|---|
| retrieve | BM25 (`rank-bm25`) and dense search (`paraphrase-multilingual-MiniLM-L12-v2`, Qdrant) over 2,345 chunks; fused with RRF (k=60); the top 10 are re-scored by a multilingual cross-encoder (`bge-reranker-v2-m3`, int8) |
| grade | the best reranker score is compared with a threshold calibrated on answerable vs unanswerable questions |
| rewrite | for borderline scores only: the LLM (or a stop-word filter without an LLM) rewrites the question into search keywords, once |
| generate | an LLM answers in Indonesian using only the retrieved text, citing `[n]`; without an LLM it returns the most relevant sentences from the top sources |
| verify | the answer must cite at least one source and only sources it was given; otherwise it is replaced by the extractive answer. If the LLM says the sources do not contain the answer, the assistant abstains |

Retrieved article text is passed to the LLM as quoted data, and the system prompt tells it to ignore instructions inside it.

## Results (measured, 52 questions)

`eval/questions.jsonl`: 39 questions whose answer is in one known article (written from the article text, 8 per topic, half asking for a specific fact and half paraphrased) and 13 questions the corpus cannot answer (off-topic or about other years). Retrieval is scored at article level (chunks collapsed to their article).

| Retrieval mode | hit@1 | hit@3 | hit@5 | MRR | time per query |
|---|---|---|---|---|---|
| BM25 | 0.79 | 1.00 | 1.00 | 0.893 | 5 ms |
| Dense (MiniLM) | 0.69 | 0.87 | 0.92 | 0.794 | 88 ms |
| Hybrid (BM25 + dense, RRF) | 0.69 | 0.95 | 0.95 | 0.824 | 22 ms |
| **Hybrid + rerank** (deployed) | **0.87** | **1.00** | **1.00** | **0.932** | ~3.3 s on CPU (pool of 10) |

What this says, without spin:
- On this question set **BM25 alone is already strong** (every gold article in its top 3). Most questions contain names, numbers and institutions that appear verbatim in the article, which favours keyword search. The questions were written from the article text, so they probably overstate lexical overlap compared with questions real users would ask.
- The small multilingual embedding model is the weak part: dense and hybrid retrieval score *below* BM25 here. A stronger Indonesian embedder is the obvious next experiment.
- The reranker is worth its cost for two reasons: it lifts top-1 accuracy (0.79 → 0.87) and its score separates answerable from unanswerable questions, which is what the abstain rule needs.
- Rerank pool size (`eval/run_pool_sweep.py`): 6 / 10 / 15 / 20 candidates give hit@5 of 0.95 / 1.00 / 1.00 / 1.00 at 2.3 / 3.3 / 4.5 / 5.9 s per query. 10 is deployed.

**Abstention.** With a pool of 10, the best reranker score on unanswerable questions is at most 2.0 and the lowest on answerable ones is 3.3; the threshold is 2.5. End to end (`eval/run_end_to_end.py`, no LLM): 39/39 answerable questions answered with the gold article among the cited sources, 13/13 unanswerable questions abstained. **The threshold was tuned on these same 52 questions**, so this is an in-sample number; with a gap this small on 13 negatives it will not be that clean on new questions. Use `MIN_RERANK_SCORE` to move it.

## What is and is not tested

- `pytest` (25 tests, no model downloads, about 3 s): chunking and text cleaning, BM25, RRF, every graph path (generative, invalid or missing citations, no LLM, abstain, one rewrite then abstain) with a fake chat model, and the API (validation, rate limit, UI page).
- The real retrieval stack and the extractive API were run locally end to end (numbers above).
- **The LLM path** is unit-tested with a fake model and was tried by hand against a local Ollama `qwen2.5:3b` on a handful of questions (correct cited answer, a missing-citation fallback, and a correct refusal). It has not been run against Anthropic or another hosted API (needs a key) and has no systematic generation evaluation.
- GitHub Actions runs the tests and, in a second job, builds the Docker image, starts the container and asks it one answerable and one unanswerable question.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/build_index.py        # ~2 min on CPU, downloads the embedding model (~220 MB)
uvicorn newsrag.api:app_factory --factory --port 7860   # needs PYTHONPATH=src; the reranker (~570 MB) downloads on first start
```

Open http://127.0.0.1:7860. API: `POST /api/ask` with `{"question": "...", "topic": null}` returns `answer`, `mode` (generative / extractive / abstain), `verified`, `sources[]`, the LangGraph `trace` and `latency_ms`. `GET /health` reports the active mode.

With a local LLM (optional, no key, nothing leaves your machine): install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, and start the app; it detects the model automatically (`LLM_MODEL` overrides). On a CPU-only laptop a generated answer takes roughly 10 to 45 s, and the 3B model sometimes forgets to cite a source; the verify step then falls back to quoted sentences (seen in 2 of 4 manual tries; not measured systematically).

With a hosted LLM (optional): set environment variables (names in `.env.example`; the app does not read a `.env` file), e.g. `ANTHROPIC_API_KEY=...` (provider is auto-detected), or `LLM_PROVIDER=openai OPENAI_API_KEY=... OPENAI_BASE_URL=... LLM_MODEL=...` for any OpenAI-compatible API.

Docker: `docker build -t news-rag . && docker run -p 7860:7860 news-rag` (models and index are baked into the image; port 7860 matches Hugging Face Spaces).

Streamlit version for hosting (`demo/streamlit_app.py`, same pipeline, about 1.6 GB of memory): `pip install -r demo/requirements.txt && streamlit run demo/streamlit_app.py`. On Streamlit Community Cloud, put the LLM variables from `.env.example` in the app's Secrets; without them, or when the provider's quota runs out, the demo quotes sentences instead. The built index is committed so the demo does not rebuild it on every cold start; rerun `scripts/build_index.py` after changing the data or the embedding model.

The vector index is embedded Qdrant, which allows only one process at a time: run a single uvicorn worker, and stop the app before running the eval scripts.

Public-demo guard rails: questions are capped at 300 characters, 12 requests per minute per IP, and the LLM is used only if a key is set on the server.

## Evaluation scripts

```bash
python eval/run_retrieval_eval.py     # four retrieval modes, hit@k / MRR, writes eval/results_minilm.json
python eval/run_pool_sweep.py         # rerank pool size: accuracy vs latency
python eval/run_end_to_end.py         # deployed configuration, answerable vs unanswerable
```

## Data and limits

- Corpus: 1,000 Detik.com articles from my public [Indonesian news summarization dataset](https://github.com/gabriellaclairine/indonesian-news-summarization-dataset), five topics × 200 articles. Article text belongs to Detik.com; every answer links back to the original article.
- The corpus is a snapshot, so the assistant knows nothing after October 2025. It is not a general news search.
- The page-furniture text found in 985 of 1,000 scraped articles ("SCROLL TO CONTINUE WITH CONTENT", "ADVERTISEMENT") is stripped before chunking.
- Near-duplicate articles exist in the corpus, so the same story can appear twice among the sources.

# RAG Medical Q&A Evaluation Pipeline

This project evaluates retrieval-augmented generation (RAG) strategies for
medical multiple choice questions using allergy and immunology PDFs. It builds
vector indexes for different chunking methods, runs RAG and no-RAG baselines,
and writes per-PDF accuracy reports for comparison.

## What this does
- Loads medical textbooks from `books/` and chunks them with multiple strategies.
- Builds persistent vector stores per strategy.
- Evaluates a question bank from a SQL database (default SQLite).
- Compares no-RAG vs RAG strategies and saves detailed outputs.
- Optional evidence filtering for relevance before LLM generation.

## Quick start
1) Create and activate a virtual environment.
2) Install deps:
   - `pip install -r requirements.txt`
3) Configure secrets:
   - `cp .env.example .env` and fill in API keys.
4) Add PDFs to `books/`.
5) Verify setup:
   - `python verify_setup.py`
6) Build indexes:
   - `python build_indexes.py`
7) Provide questions as in format shown in `questions.db`
8) Run evaluation:
   - `python evaluation.py`

## Configuration
All settings live in `config.py`. Highlights:
- Embeddings:
  - `EMBEDDING_TYPE`: `openrouter`, `openai`, or `huggingface`
  - `EMBEDDING_MODEL`: model name for the chosen provider
- LLM:
  - `LLM_TYPE`: `deepseek`, `openrouter`, or `openai`
  - `LLM_MODEL`: model name for the chosen provider
- Chunking and retrieval parameters:
  - `NAIVE_CHAR_CHUNK_SIZE`, `SEMANTIC_BUFFER_SIZE`, etc.
  - `TOP_K_RETRIEVAL`
- Evidence filtering:
  - `ENABLE_EVIDENCE_FILTERING`
  - `EVIDENCE_FILTER_METHOD` (`llm`, `cross_encoder`, `embedding_threshold`)
  - `EVIDENCE_FILTER_THRESHOLD`, `EVIDENCE_FILTER_MAX_NODES`

Environment variables are loaded from `.env`:
- `OPENAI_API_KEY` (only if using OpenAI models)
- `OPENROUTER_API_KEY`
- `DEEPSEEK_API_KEY`
- `DATABASE_URL` (defaults to `sqlite:///questions.db`)

## Data requirements
### Source PDFs
Place your knowledge base PDFs in `books/`. The chunkers read from this folder.

### Question database
The evaluator expects a `questions` table with these columns:
- `id`, `filename`, `chapter_number`, `chapter_title`, `question_number`
- `question_text`, `option_a`, `option_b`, `option_c`, `option_d`
- `correct_answer` (A-D), `has_image` (0 or 1)


## Build vector indexes
Persisted indexes live under `vector_stores/`.
```
python build_indexes.py
python build_indexes.py --list
python build_indexes.py --strategies naive semantic paragraph
python build_indexes.py --force
python build_indexes.py --delete semantic
```

## Run evaluation
Default evaluation uses persistent stores if present.
```
python evaluation.py
python evaluation.py --no-persistent
python evaluation.py --force-rebuild
```

Outputs land in `results/`:
- `detailed_results_*.csv`
- `metrics_summary_*.json`
- `per_pdf_metrics_*.json`
- `per_pdf_summary_*.csv`

## Chunking strategies
Supported strategies in `chunking.py`:
- `naive`: fixed-size character chunks with overlap.
- `semantic`: embedding-based boundaries.
- `paragraph`: paragraph-aware splitting.
- `context_enriched`: adds LLM or keyword context to each chunk.
- `structure_aware`: preserves chapter/section/subsection headings.

Use `build_indexes.py --strategies` to select specific strategies. The default
evaluation uses a subset; edit `evaluation.py` to customize the list.

## Evidence filtering
Enable relevance filtering by setting:
- `ENABLE_EVIDENCE_FILTERING = True` in `config.py`

Filtering options:
- `llm`: LLM relevance scoring (slowest, most accurate)
- `cross_encoder`: reranking with a cross-encoder
- `embedding_threshold`: uses similarity score thresholds (fastest)

Optional noise filtering can remove likely header/footer artifacts before
relevance scoring.


## Project layout
- `build_indexes.py`: build and manage persistent vector stores.
- `evaluation.py`: main evaluation pipeline.
- `chunking.py`: chunking strategies and text cleaning.
- `structure_chunking.py`: heading-aware chunking.
- `filtered_retriever.py` and `evidence_filter.py`: relevance filtering.
- `openrouter_embeddings.py` and `deepseek_llm.py`: API adapters.
- `verify_setup.py`: preflight checks.

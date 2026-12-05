# LedgerLens

Question answering over SEC filings (10-Ks, 10-Qs, 8-Ks, earnings releases) with
**cited answers**: every answer points to the filing and page it came from.

Retrieval quality is measured on [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench),
a published benchmark of 150 analyst-style questions with expert-annotated evidence pages.

## How it works

```mermaid
flowchart LR
    subgraph offline["Offline: ingestion"]
        PDF["84 FinanceBench PDFs"] --> P["PyMuPDF<br/>section-aware chunking<br/>(token-limited)"]
        P --> E["bge-base-en-v1.5<br/>embeddings"]
        E --> DB[("PostgreSQL + pgvector<br/>documents / chunks / embeddings")]
    end
    subgraph online["Online: per question (FastAPI /ask)"]
        Q["Question"] --> V["Vector search<br/>(pgvector, cosine)"]
        Q --> B["BM25<br/>(bm25s, metadata-prefixed)"]
        V --> R["Reciprocal Rank Fusion<br/>top 5 chunks"]
        B --> R
        R --> L["Qwen2.5-3B via Ollama<br/>cited answer"]
        L --> A["answer + citations<br/>(doc, page range)"]
    end
    DB --> V
    DB --> B
```

1. **Ingestion** (`ingest/`): PDFs are parsed page by page with PyMuPDF, split into sections at
   `Item N` headings, and cut into chunks that fit the embedding model's 512-token window. Each
   chunk stores the **page range** it covers (`page_index` to `page_end`), because about half of
   all chunks cross a page break.
2. **Hybrid retrieval** (`rag/retrieve.py`): a vector search in Postgres and a BM25 search each
   return 20 candidates, which are merged with Reciprocal Rank Fusion. BM25 indexes
   each chunk with its company, filing type and fiscal year, so "3M" or "FY2018" in a
   question can match.
3. **Generation** (`rag/generate.py`): the top N (user provided) chunks are numbered and sent to a local LLM
   with rules to answer only from the sources, cite them as `[n]`, show arithmetic, refuse
   investment advice, and say "I don't know" when the answer isn't there. The `[n]` markers
   are mapped back to document and page for the response.

## Stack

| Layer | Tool |
|---|---|
| PDF parsing | PyMuPDF |
| Embeddings | `BAAI/bge-base-en-v1.5` (sentence-transformers; GPU locally, CPU in Docker) |
| Vector store + data | PostgreSQL 17 with pgvector |
| Keyword search | bm25s + PyStemmer |
| LLM | Qwen2.5-3B-Instruct (4-bit) served by Ollama |
| Prompting | LangChain core prompt templates |
| API | FastAPI, Pydantic, Uvicorn |
| Packaging | Docker, Docker Compose |
| Tests / lint | pytest, ruff |

## Evaluation

Retrieval on all 150 FinanceBench questions, top 5 chunks per question
(`python -m eval.run_eval`, about 30 seconds, no LLM needed):

| Metric | All questions | Domain-relevant | Metrics-generated | Novel-generated |
|---|---|---|---|---|
| Right filing in top 5 (doc@5) | **82.0%** | 86.0% | 76.0% | 84.0% |
| Gold page inside a retrieved chunk's page range (**recall@5**) | **30.0%** | 20.0% | 28.0% | 42.0% |

- **Finding the filing is solved; finding the page is not.** The right filing is in the top 5
  for 82% of questions, the right page for 30%.
- **Labelling chunks with page ranges** (instead of only their first page) moved recall@5 from
  19.3% to 30.0% without changing retrieval. Numeric questions answered from financial
  statements gained most (6% to 28%), because statements often start right after a page break.
- Retrieval latency is about 0.08 s per question (median) on a laptop GPU.

Per-question results (including what was retrieved for each miss) are written to
`eval/results/` as CSV.

## Running it

### Requirements
- Python 3.12, Docker with Docker Compose
- [Ollama](https://ollama.com) with the model: `ollama pull qwen2.5:3b-instruct`
- An NVIDIA GPU is optional; it makes ingestion much faster

### 1. Configure
```bash
cp .env.example .env          # then set POSTGRES_PASSWORD and DATABASE_URL
python -m venv venv && source venv/bin/activate
pip install -e ".[ingest,dev]"
```

### 2. Start the database and load the filings
```bash
docker compose up -d postgres            # creates the tables on first start
python -m ingest.download                # FinanceBench questions + the filings' PDFs
python -m ingest.ingest                  # parse, chunk, embed, store (all PDFs)
python -m ingest.ingest --file 3M_2018_10K.pdf   # or just one
```
Point `DATABASE_URL` in `.env` at the compose database (`localhost:5435`) when running these
scripts from your machine.

### 3. Run the API
In Docker (the API container reaches Ollama on your machine through
`host.docker.internal`, so Ollama must listen on all interfaces, e.g. `OLLAMA_HOST=0.0.0.0`):
```bash
docker compose up -d --build
```
Or locally:
```bash
uvicorn app.main:app --reload
```

### 4. Ask a question
```bash
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "What is the FY2018 capital expenditure amount (in USD millions) for 3M?"}'
```
Or use the interactive docs at <http://localhost:8000/docs>. `GET /health` reports whether
the database and the LLM are reachable (HTTP 503 if not).

The response contains the answer, the sources it cited (filing, pages), the five retrieved
chunks, token counts, and the time spent on retrieval and generation.

## Evaluation and tests

```bash
python -m eval.run_eval                  # retrieval metrics, top 5 (default)
python -m eval.run_eval --top-k 10       # recall@10
python -m eval.run_eval --mode api       # every question through the running /ask API (uses the LLM)
pytest                                   # unit tests: no database, LLM or model needed
ruff check .
```

## Project layout

```
ingest/     download.py   FinanceBench rows + filing PDFs
            parse.py      PyMuPDF parsing, section split, token-limited chunks with page ranges
            embed.py      bge-base wrapper: token counting, document/query embeddings
            ingest.py     writes documents, chunks and embeddings to Postgres
rag/        retrieve.py   vector + BM25 search, Reciprocal Rank Fusion
            generate.py   prompt building, LLM call, citation mapping
            llm.py        Ollama client
            prompts.py    system rules and user template
app/        main.py       FastAPI: POST /ask, GET /health
            schemas.py    request validation
eval/       run_eval.py   FinanceBench retrieval metrics (direct or through the API)
pgsql/      create_table.sql   schema: documents, chunks (with page ranges), embeddings
tests/      unit tests for metrics, retrieval fusion, citations and prompts
```

## Limitations

- **Page-level retrieval is the bottleneck** (30% recall@5). Chunks are cut by token count, so
  tables and statements can be split, and table rows lose their labels in plain text
  extraction.
- **The LLM is small.** Qwen2.5-3B runs on a 4 GB laptop GPU; it follows the citation rules
  less reliably than larger models and is weaker at multi-step arithmetic.
- **Answer quality is not yet measured** against FinanceBench's gold answers; the evaluation
  above covers retrieval only.
- **No investment advice.** The system answers from filings only and is not financial advice.

## Data and license notes

FinanceBench is published by Patronus AI under **CC BY-NC 4.0** (non-commercial use). The
filings are public SEC documents. This project is for learning and portfolio purposes.

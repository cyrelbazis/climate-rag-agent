# climate-rag-agent

[![CI](https://github.com/cyrelbazis/climate-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/cyrelbazis/climate-rag-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

An **agentic RAG** assistant that answers climate questions from IPCC reports and official French
climate statistics, with **page-level citations**, and an **evaluation harness** that measures
whether the agent is worth its extra cost.

I built this personal project to understand what happens under the hood of retrieval-augmented
generation and tool-using agents. It is therefore written **without an LLM framework**: chunking,
vector search, prompting and the agent loop are plain, tested Python
([ADR 0001](docs/adr/0001-no-llm-framework.md)).

A real run: a comparative question whose evidence is split between a French and an English
report. The agent searches each report separately, in French, and still finds the English
passage thanks to multilingual embeddings.

```text
$ climate-rag ask "Compare le budget carbone restant pour 1,5 °C du rapport spécial de 2018 et du rapport de synthèse de 2023"
> search_documents({'query': 'budget carbone restant 1,5 °C', 'source_id': 'ipcc-sr15-spm-fr'}) -> 5 results
> search_documents({'query': 'budget carbone restant 1,5 °C', 'source_id': 'ipcc-ar6-syr-spm'}) -> 5 results
╭─────────────────────────────────────────── Answer ───────────────────────────────────────────╮
│ Le rapport spécial de 2018 (SR15) estimait le budget carbone restant pour 1,5 °C (avec une   │
│ probabilité de 50 %) entre 420 GtCO₂ (66 % de probabilité) et 580 GtCO₂ (50 % de             │
│ probabilité), en utilisant la température moyenne de l'air à la surface du globe. [...] [1][2]│
│                                                                                              │
│ Le rapport de synthèse de 2023 (AR6 SYR) indique que le budget carbone restant pour 1,5 °C   │
│ (50 % de probabilité) se situe entre 300 GtCO₂ (cas à fortes émissions non-CO₂) et 600 GtCO₂ │
│ (cas à faibles émissions non-CO₂), contre 500 GtCO₂ dans le cas central [6].                 │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
```

## Features

- **Ingestion**: corpus declared in [`data/sources.toml`](data/sources.toml), PDF download,
  page-level text extraction, sentence-aware chunking with overlap.
- **Multilingual semantic search**: local `multilingual-e5-small` embeddings, so a French question
  finds evidence in an English report. Exact cosine search over a Parquet-backed NumPy index.
- **Two assistants behind one interface**:
  - `simple`: one retrieval with the raw question, then a cited answer (1 LLM call);
  - `agent`: the LLM drives a `search_documents` tool, splits comparative questions, targets a
    specific report, rephrases when a search fails, and stops when it has enough evidence
    (bounded by a step budget).
- **Grounded answers**: every fact cites a numbered excerpt, mapped back to its document and page.
  The assistant says when the documents do not contain the answer.
- **Evaluation**: 18-question golden set, retrieval metrics (evidence recall, MRR), answer accuracy
  graded by an LLM-as-judge, plus LLM calls, tokens and latency per assistant.
- **Interfaces**: Typer CLI, FastAPI REST API, Docker image.
- **Engineering**: typed (`mypy`), linted and formatted (`ruff`), 48 unit tests running without
  network or API key, pre-commit hooks, GitHub Actions CI, architecture decision records.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Indexing"]
        A[PDF reports] --> B[Page text] --> C[Chunks] --> D[Embeddings] --> E[(Parquet index)]
    end
    subgraph Online["Question answering"]
        Q[Question] --> L[LLM agent]
        L -->|search_documents| R[Retriever]
        R -->|numbered excerpts| L
        L --> O[Answer with cited pages]
    end
    E --> R
```

More detail, including the agent loop sequence diagram: [docs/architecture.md](docs/architecture.md).

## Quickstart

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), a
[Mistral API key](https://console.mistral.ai/api-keys).

```bash
git clone https://github.com/cyrelbazis/climate-rag-agent.git
cd climate-rag-agent
make install-local            # dependencies + local embedding model + pre-commit hooks
cp .env.example .env          # then set MISTRAL_API_KEY in .env
make ingest                   # download the 4 reports and build the index (about 1 minute)
uv run climate-rag ask "Quelle est l'empreinte carbone d'un Français ?"
```

## Usage

```bash
uv run climate-rag ask "Quel est le premier secteur émetteur en France ?" --mode simple
uv run climate-rag ask "When will warming reach 1.5°C at the current pace?" --mode agent
uv run climate-rag eval-retrieval        # retrieval metrics only: free, no LLM call
uv run climate-rag eval --limit 5        # answer accuracy with an LLM-as-judge
uv run climate-rag serve                 # REST API, docs at http://localhost:8000/docs
```

REST API:

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Quelle part de l’empreinte carbone vient des importations ?", "mode": "agent"}'
```

Docker (the index is built on the host with `make ingest` and mounted, not baked into the image):

```bash
make docker-build
docker run --rm -p 8000:8000 --env-file .env -v "$PWD/data:/app/data" climate-rag-agent
```

## Evaluation

The golden set ([`eval/golden_set.jsonl`](eval/golden_set.jsonl)) contains 18 questions written
from the documents, each with a reference answer and the page(s) holding the evidence. It
includes cross-lingual questions, two multi-hop comparisons and one question the corpus cannot
answer (the correct behaviour is to say so).

**Retrieval** (deterministic, no LLM), top 5 chunks:

| Retriever | Evidence recall@5 | MRR@5 |
|---|---|---|
| Lexical baseline (hashing bag of words) | 41% | 0.27 |
| `multilingual-e5-small` | **71%** | **0.57** |

**Answers** (`mistral-small-latest`, graded by an LLM-as-judge), averages per question:

| Assistant | Accuracy | Evidence recall | Cites sources | LLM calls | Tokens | Latency |
|---|---|---|---|---|---|---|
| Simple RAG | 67% | 71% | 94% | 1.0 | 1,496 | 1.2 s |
| Agent, initial prompt | 78% | 74% | 89% | 2.0 | 2,896 | 2.0 s |
| Agent, final prompt | **78%** | **82%** | 89% | 2.0 | 3,260 | 2.1 s |

How to read it:

- **The agent answers more questions correctly than the simple pipeline (14 vs 12 out of 18),
  for about twice the tokens and latency.** Its gains come from comparative and multi-part
  questions, which one retrieval with the raw question cannot cover.
- **Both refuse the unanswerable question** instead of inventing a number.
- **The prompt iteration was evaluation-driven.** Real runs showed the agent missing the English
  synthesis report, then putting the report name in its query (which matched title pages). The
  fix raised evidence recall from 74% to 82%. Accuracy did not move: a difference of one
  question out of 18 is within the noise of the LLM and of the judge, so no gain is claimed.

Limits of this evaluation: 18 questions is enough to compare approaches, not to estimate accuracy
precisely. The judge is an LLM and makes mistakes: in one run it accepted 31% for a reference of
34%. Every verdict is saved with its reason in `eval/results/` for manual review.

## Design decisions

| Decision | Why | ADR |
|---|---|---|
| No LLM framework | Understand and test every step | [0001](docs/adr/0001-no-llm-framework.md) |
| NumPy + Parquet index, no vector DB | ~650 chunks: exact search in ~1 ms, nothing to operate | [0002](docs/adr/0002-numpy-parquet-index.md) |
| Local multilingual embeddings | Cross-lingual retrieval, no cost, data stays local | [0003](docs/adr/0003-local-multilingual-embeddings.md) |
| Mistral behind a 1-method interface | European provider, reversible choice, testable with fakes | [0004](docs/adr/0004-llm-provider-abstraction.md) |

## Project structure

```text
├── data/sources.toml          # corpus manifest (PDFs are downloaded, not committed)
├── docs/                      # architecture and ADRs
├── eval/golden_set.jsonl      # evaluation questions with expected evidence pages
├── src/climate_rag/
│   ├── ingestion.py           # download, PDF extraction, chunking
│   ├── embeddings.py          # Embedder protocol, E5 model, hashing baseline
│   ├── index.py               # VectorIndex (NumPy + Parquet), Retriever
│   ├── llm.py                 # LLMClient protocol, Mistral HTTP client
│   ├── prompts.py             # all prompts
│   ├── rag.py                 # simple RAG, Answer, citations
│   ├── agent.py               # agentic RAG: tool-calling loop
│   ├── evaluation.py          # metrics and LLM-as-judge
│   ├── factory.py             # wiring from settings
│   ├── api.py                 # FastAPI app
│   └── cli.py                 # Typer CLI
└── tests/                     # unit tests (fake LLM, hashing embedder)
```

## Development

```bash
make check        # ruff lint + format check, mypy, pytest with coverage (what CI runs)
make format       # auto-format and auto-fix
```

- Branches and pull requests for every change, [Conventional Commits](https://www.conventionalcommits.org/),
  squash merges, CI required to be green.
- Unit tests never call the network: the LLM is replaced by a scripted `FakeLLM` and embeddings by
  a deterministic `HashingEmbedder`. CI therefore installs no PyTorch.
- Secrets live in `.env` (git-ignored) and are typed as `SecretStr` so they never appear in logs.

## Limitations and next steps

- **Evaluation size**: grow the golden set and repeat runs to separate real gains from noise;
  add a stronger judge model and a human-annotated sample.
- **PDF tables and charts** are extracted as flat text and lose their structure; a layout-aware
  parser (e.g. Docling) would help for the statistics report.
- **Retrieval**: add hybrid search (BM25 + embeddings with reciprocal rank fusion) and a
  cross-encoder reranker, then measure the gain with `eval-retrieval`.
- **Chunks never span two pages**, to keep citations exact; ideas split across a page break are
  partly mitigated by the overlap.
- **Observability**: trace each agent step (e.g. OpenTelemetry or Langfuse) instead of logs.
- **Single-turn**: no conversation memory yet.

## Data and license

Code under the MIT license. The documents belong to their publishers (IPCC; SDES and I4CE) and
are downloaded from their original locations, not redistributed in this repository.

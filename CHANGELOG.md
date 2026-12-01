# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-01

### Added

- Ingestion pipeline: corpus manifest, PDF download, page extraction, sentence-aware chunking.
- Local multilingual embeddings (multilingual-e5-small) and a lexical hashing baseline.
- Vector index with exact cosine search, persisted as Parquet.
- Mistral chat client over HTTP with retries and token accounting.
- Simple RAG pipeline with numbered, page-level citations.
- Agentic RAG: tool-calling loop with query reformulation, source filtering and a step budget.
- Evaluation: golden set of 18 questions, retrieval metrics (evidence recall, MRR) and
  LLM-as-judge answer accuracy, with cost and latency per assistant.
- Typer CLI, FastAPI REST API and Docker image.
- Agent prompt tuned from real runs: target the named report, content-only queries
  (evidence recall 74% to 82% on the golden set).
- Mistral client honours `Retry-After` on rate limits.
- CI (ruff, mypy, pytest), pre-commit hooks, architecture decision records.

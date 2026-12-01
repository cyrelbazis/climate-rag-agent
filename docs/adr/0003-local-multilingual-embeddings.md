# ADR 0003 - Local multilingual embeddings (multilingual-e5-small)

- Status: accepted
- Date: 2026-12-01

## Context

The corpus mixes English (IPCC AR6 synthesis report) and French documents, and users ask
questions in French. Embeddings can come from an API (Mistral, OpenAI) or from a local model.

## Decision

Use `intfloat/multilingual-e5-small` locally with `sentence-transformers`: 118M parameters,
384 dimensions, trained for cross-lingual retrieval. The model expects the prefixes `passage: `
for documents and `query: ` for questions; they are added by `E5Embedder`.

The model and PyTorch are an optional dependency (`uv sync --extra local`). Unit tests and CI use
`HashingEmbedder`, a deterministic bag-of-words baseline, so CI does not download several GB.

## Consequences

- No per-call cost, no rate limit, and documents never leave the machine during indexing.
- Indexing the corpus takes under a minute on a laptop; embedding a query takes milliseconds.
  Small models use less energy, in line with digital sobriety.
- Measured on the golden set, e5 retrieves the expected evidence for 71% of the questions in the
  top 5, against 41% for the lexical baseline (see README).
- A larger model (e.g. `multilingual-e5-large`, `bge-m3`) could improve recall; the evaluation
  harness makes that comparison a one-line change.

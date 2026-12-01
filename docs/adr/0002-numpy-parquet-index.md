# ADR 0002 - Exact search over a NumPy matrix persisted in Parquet, no vector database

- Status: accepted
- Date: 2026-12-01

## Context

The corpus is four reports, about 650 chunks of 1,000 characters, with 384-dimensional embeddings
(about 1 MB of vectors). Options considered: a vector database (Qdrant, Chroma), Postgres with
`pgvector`, or an in-memory matrix.

## Decision

Store chunks and embeddings in a single Parquet file and search with one matrix-vector product
(`embeddings @ query`). Vectors are L2-normalised at embedding time, so the dot product is the
cosine similarity. The name of the embedding model is stored in the Parquet metadata, and the
retriever refuses to query an index built with another model.

## Consequences

- Exact (not approximate) nearest-neighbour search in about a millisecond, no server to run,
  and an index file that can be inspected with any Parquet tool (DuckDB, pandas, Spark).
- Brute force scales linearly: past roughly a million chunks, or with concurrent writers,
  metadata filtering and incremental updates, a dedicated store becomes worth its operational
  cost. `pgvector` would be the first candidate where Postgres is already operated. The
  `VectorIndex` class is the only component to replace.

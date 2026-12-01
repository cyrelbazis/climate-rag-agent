"""A minimal vector index: exact search over a NumPy matrix, persisted as a single Parquet file.

At this corpus size (a few thousand chunks) exact search takes about a millisecond, so a vector
database would add operational cost without benefit. See docs/adr/0002-numpy-parquet-index.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from climate_rag.embeddings import Embedder, Matrix, Vector
from climate_rag.models import Chunk, SearchResult

_MODEL_KEY = b"embedding_model"


@dataclass
class VectorIndex:
    chunks: list[Chunk]
    embeddings: Matrix  # one L2-normalised row per chunk
    embedding_model: str  # queries must be embedded with the same model
    _source_ids: NDArray[np.str_] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.chunks) != len(self.embeddings):
            raise ValueError("There must be exactly one embedding per chunk")
        self._source_ids = np.array([chunk.source_id for chunk in self.chunks])

    def __len__(self) -> int:
        return len(self.chunks)

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder) -> "VectorIndex":
        embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
        return cls(list(chunks), embeddings, embedder.name)

    def search(
        self, query_vector: Vector, k: int, source_id: str | None = None
    ) -> list[SearchResult]:
        """Return the `k` chunks most similar to the query, optionally within a single source."""
        scores = self.embeddings @ query_vector  # cosine similarity, vectors are normalised
        if source_id is not None:
            scores = np.where(self._source_ids == source_id, scores, -np.inf)
        top = np.argsort(-scores)[: min(k, len(self))]
        return [
            SearchResult(self.chunks[i], float(scores[i])) for i in top if np.isfinite(scores[i])
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        dim = self.embeddings.shape[1]
        table = pa.table(
            {
                "id": [chunk.id for chunk in self.chunks],
                "source_id": [chunk.source_id for chunk in self.chunks],
                "page": [chunk.page for chunk in self.chunks],
                "text": [chunk.text for chunk in self.chunks],
                "embedding": pa.FixedSizeListArray.from_arrays(
                    pa.array(self.embeddings.ravel(), type=pa.float32()), dim
                ),
            }
        ).replace_schema_metadata({_MODEL_KEY: self.embedding_model.encode()})
        pq.write_table(table, path)

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        table = pq.read_table(path)
        columns = table.select(["id", "source_id", "page", "text"]).to_pydict()
        chunks = [
            Chunk(id=id_, source_id=source_id, page=page, text=text)
            for id_, source_id, page, text in zip(
                columns["id"], columns["source_id"], columns["page"], columns["text"], strict=True
            )
        ]
        embedding_column = table.column("embedding").combine_chunks()
        dim = embedding_column.type.list_size
        embeddings = embedding_column.flatten().to_numpy().reshape(-1, dim).astype(np.float32)
        model = table.schema.metadata[_MODEL_KEY].decode()
        return cls(chunks, embeddings, model)


class Retriever:
    """Embeds the question and searches the index."""

    def __init__(self, index: VectorIndex, embedder: Embedder):
        if index.embedding_model != embedder.name:
            raise ValueError(
                f"The index was built with '{index.embedding_model}' but queries would be embedded "
                f"with '{embedder.name}'. Rebuild the index with `climate-rag ingest`."
            )
        self.index = index
        self.embedder = embedder

    def retrieve(self, query: str, k: int, source_id: str | None = None) -> list[SearchResult]:
        return self.index.search(self.embedder.embed_query(query), k, source_id)

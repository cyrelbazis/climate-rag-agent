from pathlib import Path

import numpy as np
import pytest

from climate_rag.embeddings import HashingEmbedder
from climate_rag.index import Retriever, VectorIndex


def test_hashing_embedder_is_deterministic_and_normalised(embedder: HashingEmbedder) -> None:
    first = embedder.embed_query("carbon footprint")
    second = embedder.embed_query("carbon footprint")

    np.testing.assert_array_equal(first, second)
    assert np.linalg.norm(first) == pytest.approx(1.0)


def test_search_returns_the_most_similar_chunk_first(retriever: Retriever) -> None:
    results = retriever.retrieve("What is the carbon footprint of France?", k=2)

    assert results[0].chunk.id == "stats:p5:c0"
    assert results[0].score >= results[1].score


def test_search_can_be_restricted_to_one_source(retriever: Retriever) -> None:
    results = retriever.retrieve("France carbon footprint", k=4, source_id="ipcc")

    assert results
    assert all(result.chunk.source_id == "ipcc" for result in results)


def test_k_larger_than_index_returns_everything(retriever: Retriever) -> None:
    assert len(retriever.retrieve("climate", k=100)) == 4


def test_save_and_load_roundtrip(index: VectorIndex, tmp_path: Path) -> None:
    path = tmp_path / "index" / "chunks.parquet"

    index.save(path)
    loaded = VectorIndex.load(path)

    assert loaded.chunks == index.chunks
    assert loaded.embedding_model == index.embedding_model
    np.testing.assert_allclose(loaded.embeddings, index.embeddings)


def test_retriever_refuses_a_different_embedding_model(index: VectorIndex) -> None:
    with pytest.raises(ValueError, match="Rebuild the index"):
        Retriever(index, HashingEmbedder(dim=128))

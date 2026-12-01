import pytest

from climate_rag.embeddings import HashingEmbedder
from climate_rag.index import Retriever, VectorIndex
from climate_rag.models import Chunk

CORPUS = [
    Chunk("ipcc:p1:c0", "ipcc", 1, "Global surface temperature has increased by 1.1 °C."),
    Chunk("ipcc:p2:c0", "ipcc", 2, "Sea level rise will continue for centuries."),
    Chunk("stats:p5:c0", "stats", 5, "The carbon footprint of France is 9 tonnes per person."),
    Chunk("stats:p6:c0", "stats", 6, "Transport is the first emitting sector in France."),
]


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=256)


@pytest.fixture
def index(embedder: HashingEmbedder) -> VectorIndex:
    return VectorIndex.build(CORPUS, embedder)


@pytest.fixture
def retriever(index: VectorIndex, embedder: HashingEmbedder) -> Retriever:
    return Retriever(index, embedder)

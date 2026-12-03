import numpy as np

from rag.index import search

# Trois chunks avec des vecteurs à 2 nombres au lieu de 384 : assez pour tester la recherche.
CHUNKS = [
    {"source": "giec", "page": 1, "text": "chaleur"},
    {"source": "giec", "page": 2, "text": "canicule"},
    {"source": "ademe", "page": 1, "text": "voiture"},
]
VECTORS = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])


def test_most_similar_chunks_come_first():
    results = search(np.array([1.0, 0.0]), VECTORS, CHUNKS, k=2)
    assert [chunk["text"] for chunk in results] == ["chaleur", "canicule"]


def test_search_can_be_limited_to_one_document():
    results = search(np.array([1.0, 0.0]), VECTORS, CHUNKS, k=1, source="ademe")
    assert results[0]["text"] == "voiture"

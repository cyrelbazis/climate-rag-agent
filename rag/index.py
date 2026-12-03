"""Étape 4 : l'indexation. Chaque chunk devient un vecteur, puis on cherche les plus proches."""

import json
from functools import cache
from pathlib import Path

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"  # gratuit, tourne sur l'ordinateur, multilingue


@cache  # le modèle est chargé une seule fois
def load_model():
    from sentence_transformers import SentenceTransformer  # import lourd : seulement si besoin

    return SentenceTransformer(MODEL_NAME)


def embed_documents(texts):
    """Transforme les chunks en vecteurs de 384 nombres, de longueur 1."""
    return load_model().encode(["passage: " + t for t in texts], normalize_embeddings=True)


def embed_query(question):
    """Transforme la question en vecteur (le modèle veut "query: " devant une question)."""
    return load_model().encode("query: " + question, normalize_embeddings=True)


def search(query_vector, vectors, chunks, k=5, source=None):
    """Renvoie les k chunks les plus proches de la question (si besoin, dans un seul document)."""
    scores = vectors @ query_vector  # cosinus avec chaque chunk (vecteurs de longueur 1)
    if source:
        in_source = np.array([chunk["source"] == source for chunk in chunks])
        scores = np.where(in_source, scores, -np.inf)  # les autres documents sont écartés
    best = np.argsort(-scores)[:k]  # les k meilleurs scores
    return [chunks[i] for i in best]


def save(chunks, vectors, folder="data/index"):
    Path(folder).mkdir(parents=True, exist_ok=True)
    Path(folder, "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    np.save(Path(folder, "vectors.npy"), vectors)


def load(folder="data/index"):
    chunks = json.loads(Path(folder, "chunks.json").read_text())
    vectors = np.load(Path(folder, "vectors.npy"))
    return chunks, vectors

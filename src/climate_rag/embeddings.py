"""Embedding models: texts become L2-normalised vectors, so a dot product is a cosine similarity."""

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]  # shape (dim,)
Matrix = NDArray[np.float32]  # shape (n, dim)

_TOKEN = re.compile(r"\w+")


class Embedder(Protocol):
    """Anything that can embed documents and queries into the same vector space."""

    name: str

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector: ...


class E5Embedder:
    """Local multilingual E5 model, run with sentence-transformers.

    E5 models are trained with asymmetric prefixes: "passage: " for documents and "query: " for
    questions. Forgetting them silently degrades retrieval quality.
    """

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise ImportError(
                "The local embedding model needs the 'local' extra: uv sync --extra local"
            ) from error
        self.name = model_name
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._encode([f"passage: {text}" for text in texts])

    def embed_query(self, text: str) -> Vector:
        return self._encode([f"query: {text}"])[0]

    def _encode(self, texts: list[str]) -> Matrix:
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Dependency-free lexical baseline: a bag of words hashed into a fixed-size vector.

    It only matches shared words (no synonyms, no cross-lingual matching), which makes it a useful
    baseline for evaluation and a fast, deterministic embedder for unit tests.
    """

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.stack([self._embed(text) for text in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed(text)

    def _embed(self, text: str) -> Vector:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in _TOKEN.findall(text.lower()):
            # A stable hash: Python's built-in hash() is randomised between runs.
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self.dim] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector


def load_embedder(name: str) -> Embedder:
    """Build an embedder from its name, e.g. "hashing-512" or "intfloat/multilingual-e5-small"."""
    if name.startswith("hashing-"):
        return HashingEmbedder(dim=int(name.removeprefix("hashing-")))
    return E5Embedder(name)

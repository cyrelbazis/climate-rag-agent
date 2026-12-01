"""Core data structures shared across the pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """A document of the corpus, as declared in `data/sources.toml`."""

    id: str
    title: str
    publisher: str
    year: int
    language: str
    url: str


@dataclass(frozen=True)
class Page:
    """The text of one PDF page. Pages are kept so that answers can cite a page number."""

    source_id: str
    number: int  # 1-based, as printed by PDF viewers
    text: str


@dataclass(frozen=True)
class Chunk:
    """A piece of a page small enough to be embedded and given to the LLM as context."""

    id: str
    source_id: str
    page: int
    text: str


@dataclass(frozen=True)
class SearchResult:
    """A chunk returned by the retriever, with its cosine similarity to the query."""

    chunk: Chunk
    score: float

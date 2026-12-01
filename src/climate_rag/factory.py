"""Wiring: build the assistants from the settings. Used by the CLI, the API and the evaluation."""

from enum import StrEnum

from climate_rag.agent import RAGAgent
from climate_rag.config import Settings
from climate_rag.embeddings import load_embedder
from climate_rag.index import Retriever, VectorIndex
from climate_rag.ingestion import load_sources
from climate_rag.llm import LLMClient, build_llm
from climate_rag.rag import Assistant, SimpleRAG


class Mode(StrEnum):
    SIMPLE = "simple"
    AGENT = "agent"


def build_retriever(settings: Settings) -> Retriever:
    if not settings.index_path.exists():
        raise FileNotFoundError(
            f"No index at {settings.index_path}. Build it first with `climate-rag ingest`."
        )
    index = VectorIndex.load(settings.index_path)
    # The query embedder is chosen from the index metadata, so the two can never diverge.
    return Retriever(index, load_embedder(index.embedding_model))


def build_assistant(
    mode: Mode,
    settings: Settings,
    retriever: Retriever | None = None,
    llm: LLMClient | None = None,
) -> Assistant:
    retriever = retriever or build_retriever(settings)
    llm = llm or build_llm(settings)
    if mode is Mode.SIMPLE:
        return SimpleRAG(retriever, llm, k=settings.top_k)
    return RAGAgent(
        retriever,
        llm,
        load_sources(settings.sources_manifest),
        k=settings.top_k,
        max_steps=settings.agent_max_steps,
    )

"""Simple ("naive") RAG: retrieve once with the raw question, then generate a cited answer."""

import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from climate_rag.index import Retriever
from climate_rag.llm import LLMClient, Usage
from climate_rag.models import SearchResult
from climate_rag.prompts import SIMPLE_RAG_SYSTEM, format_sources

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass(frozen=True)
class Step:
    """One retrieval action, kept to show how an answer was built."""

    tool: str
    arguments: dict[str, Any]
    n_results: int


@dataclass
class Answer:
    question: str
    text: str
    sources: list[SearchResult]  # sources[i] is cited as [i + 1]
    steps: list[Step] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_seconds: float = 0.0

    @property
    def cited_numbers(self) -> set[int]:
        """Source numbers that the answer actually cites, e.g. {1, 3} for "... [1] ... [3]"."""
        return {
            int(number)
            for group in _CITATION.findall(self.text)
            for number in group.split(",")
            if 1 <= int(number) <= len(self.sources)
        }

    @property
    def cited_sources(self) -> list[tuple[int, SearchResult]]:
        return [(n, self.sources[n - 1]) for n in sorted(self.cited_numbers)]


class Assistant(Protocol):
    """Common interface of the simple RAG and the agent, used by the CLI, the API and the eval."""

    name: str

    def ask(self, question: str) -> Answer: ...


class SimpleRAG:
    name = "simple"

    def __init__(self, retriever: Retriever, llm: LLMClient, k: int = 5):
        self.retriever = retriever
        self.llm = llm
        self.k = k

    def ask(self, question: str) -> Answer:
        start = time.perf_counter()
        results = self.retriever.retrieve(question, self.k)
        messages = [
            {"role": "system", "content": SIMPLE_RAG_SYSTEM},
            {"role": "user", "content": f"Sources:\n{format_sources(results)}\n\nQ: {question}"},
        ]
        response = self.llm.chat(messages)
        return Answer(
            question=question,
            text=response.content,
            sources=results,
            steps=[Step("search", {"query": question}, len(results))],
            usage=response.usage,
            latency_seconds=time.perf_counter() - start,
        )

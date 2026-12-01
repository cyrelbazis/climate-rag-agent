"""Agentic RAG: the LLM decides what to search, how many times, and when it has enough evidence.

The loop (a minimal ReAct-style agent):
1. Send the conversation and the tool definition to the LLM.
2. If the LLM requests tool calls, execute them, append the results, and go back to 1.
3. Otherwise its message is the final answer.
A step budget guarantees termination.
"""

import time
from collections.abc import Sequence

from climate_rag.index import Retriever
from climate_rag.llm import LLMClient, Message, ToolCall, Usage
from climate_rag.models import SearchResult, Source
from climate_rag.prompts import agent_system_prompt, format_sources
from climate_rag.rag import Answer, Step

SEARCH_TOOL = "search_documents"
BUDGET_EXHAUSTED_NOTE = (
    "\n\nNote: the search budget is exhausted. Answer now with the sources found so far."
)


def search_tool_schema(source_ids: Sequence[str]) -> Message:
    """JSON schema of the search tool, in the function-calling format of the chat API."""
    return {
        "type": "function",
        "function": {
            "name": SEARCH_TOOL,
            "description": (
                "Semantic search over the climate document collection. Returns the most "
                "relevant excerpts, numbered, with their source and page."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A focused search query, in English or French.",
                    },
                    "source_id": {
                        "type": "string",
                        "enum": list(source_ids),
                        "description": "Optional: restrict the search to a single document.",
                    },
                },
                "required": ["query"],
            },
        },
    }


class _Evidence:
    """Every excerpt retrieved during one question, numbered once for consistent citations."""

    def __init__(self) -> None:
        self.results: list[SearchResult] = []
        self._numbers: dict[str, int] = {}

    def add(self, results: Sequence[SearchResult]) -> list[int]:
        numbers = []
        for result in results:
            if result.chunk.id not in self._numbers:
                self.results.append(result)
                self._numbers[result.chunk.id] = len(self.results)
            numbers.append(self._numbers[result.chunk.id])
        return numbers


class RAGAgent:
    name = "agent"

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMClient,
        sources: Sequence[Source],
        k: int = 5,
        max_steps: int = 5,
    ):
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.max_steps = max_steps
        self.source_ids = {source.id for source in sources}
        self.system_prompt = agent_system_prompt(sources)
        self.tools = [search_tool_schema(sorted(self.source_ids))]

    def ask(self, question: str) -> Answer:
        start = time.perf_counter()
        messages: list[Message] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        evidence = _Evidence()
        steps: list[Step] = []
        usage = Usage()

        for _ in range(self.max_steps):
            response = self.llm.chat(messages, tools=self.tools)
            usage.add(response.usage)
            if not response.tool_calls:
                return Answer(
                    question, response.content, evidence.results, steps, usage, _since(start)
                )
            messages.append(response.to_message())
            for call in response.tool_calls:
                content, n_results = self._execute(call, evidence)
                steps.append(Step(call.name, call.arguments, n_results))
                messages.append(
                    {"role": "tool", "name": call.name, "content": content, "tool_call_id": call.id}
                )

        # Budget exhausted: one last call, without tools, forces a final answer.
        messages[-1]["content"] += BUDGET_EXHAUSTED_NOTE
        response = self.llm.chat(messages)
        usage.add(response.usage)
        return Answer(question, response.content, evidence.results, steps, usage, _since(start))

    def _execute(self, call: ToolCall, evidence: _Evidence) -> tuple[str, int]:
        """Run a tool call. Errors go back to the model as text, so that it can correct itself."""
        if call.name != SEARCH_TOOL:
            return f"Error: unknown tool '{call.name}'. The only tool is '{SEARCH_TOOL}'.", 0
        query = call.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return "Error: the 'query' argument must be a non-empty string.", 0
        source_id = call.arguments.get("source_id")
        if source_id is not None and source_id not in self.source_ids:
            return f"Error: unknown source_id '{source_id}'.", 0

        results = self.retriever.retrieve(query, self.k, source_id)
        if not results:
            return "No results.", 0
        return format_sources(results, evidence.add(results)), len(results)


def _since(start: float) -> float:
    return time.perf_counter() - start

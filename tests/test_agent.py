from typing import Any

import pytest

from climate_rag.agent import BUDGET_EXHAUSTED_NOTE, SEARCH_TOOL, RAGAgent
from climate_rag.index import Retriever
from climate_rag.llm import LLMResponse, ToolCall, Usage
from climate_rag.models import Source
from tests.fakes import FakeLLM, text_response

SOURCES = [
    Source("ipcc", "IPCC report", "IPCC", 2023, "en", "https://example.org/ipcc.pdf"),
    Source("stats", "Climate statistics", "SDES", 2024, "fr", "https://example.org/stats.pdf"),
]


def tool_response(*arguments: dict[str, Any], name: str = SEARCH_TOOL) -> LLMResponse:
    calls = [ToolCall(f"call{i}", name, args) for i, args in enumerate(arguments)]
    return LLMResponse(content="", tool_calls=calls, usage=Usage(10, 2, 1))


def make_agent(retriever: Retriever, llm: FakeLLM, max_steps: int = 5) -> RAGAgent:
    return RAGAgent(retriever, llm, SOURCES, k=2, max_steps=max_steps)


def tool_messages(llm: FakeLLM, call_index: int) -> list[dict[str, Any]]:
    return [m for m in llm.calls[call_index][0] if m["role"] == "tool"]


def test_agent_searches_then_answers(retriever: Retriever) -> None:
    llm = FakeLLM(
        [
            tool_response({"query": "carbon footprint France"}),
            text_response("About 9 tonnes per person [1]."),
        ]
    )

    answer = make_agent(retriever, llm).ask("Quelle est l'empreinte carbone d'un Français ?")

    [tool_message] = tool_messages(llm, 1)
    assert tool_message["tool_call_id"] == "call0"
    assert "[1] (stats, p. 5)" in tool_message["content"]
    assert answer.text == "About 9 tonnes per person [1]."
    assert answer.sources[0].chunk.id == "stats:p5:c0"
    assert [step.arguments["query"] for step in answer.steps] == ["carbon footprint France"]
    assert answer.usage.calls == 2


def test_sources_are_numbered_once_across_searches(retriever: Retriever) -> None:
    llm = FakeLLM(
        [
            tool_response({"query": "carbon footprint France"}),
            tool_response({"query": "France carbon footprint per person"}),
            text_response("Answer [1]."),
        ]
    )

    answer = make_agent(retriever, llm).ask("question")

    chunk_ids = [result.chunk.id for result in answer.sources]
    assert len(chunk_ids) == len(set(chunk_ids))
    second_search = tool_messages(llm, 2)[-1]["content"]
    assert "[1] (stats, p. 5)" in second_search  # same chunk, same number


def test_tool_can_be_restricted_to_one_source(retriever: Retriever) -> None:
    llm = FakeLLM([tool_response({"query": "France", "source_id": "ipcc"}), text_response("ok")])

    answer = make_agent(retriever, llm).ask("question")

    assert all(result.chunk.source_id == "ipcc" for result in answer.sources)


@pytest.mark.parametrize(
    ("arguments", "name", "error"),
    [
        ({"query": "x"}, "delete_everything", "unknown tool"),
        ({}, SEARCH_TOOL, "non-empty string"),
        ({"query": "x", "source_id": "wikipedia"}, SEARCH_TOOL, "unknown source_id"),
    ],
)
def test_invalid_tool_calls_are_reported_to_the_model(
    retriever: Retriever, arguments: dict[str, Any], name: str, error: str
) -> None:
    llm = FakeLLM([tool_response(arguments, name=name), text_response("Sorry.")])

    answer = make_agent(retriever, llm).ask("question")

    assert error in tool_messages(llm, 1)[0]["content"]
    assert answer.text == "Sorry."
    assert answer.sources == []


def test_step_budget_forces_a_final_answer(retriever: Retriever) -> None:
    llm = FakeLLM(
        [tool_response({"query": "climate"}) for _ in range(3)] + [text_response("Final.")]
    )

    answer = make_agent(retriever, llm, max_steps=3).ask("question")

    final_messages, final_tools = llm.calls[-1]
    assert final_tools is None
    assert final_messages[-1]["content"].endswith(BUDGET_EXHAUSTED_NOTE)
    assert answer.text == "Final."
    assert len(answer.steps) == 3


def test_tool_schema_lists_the_available_sources(retriever: Retriever) -> None:
    agent = make_agent(retriever, FakeLLM([]))

    parameters = agent.tools[0]["function"]["parameters"]
    assert parameters["properties"]["source_id"]["enum"] == ["ipcc", "stats"]
    assert parameters["required"] == ["query"]
    assert "ipcc: IPCC report" in agent.system_prompt

from climate_rag.index import Retriever
from climate_rag.rag import Answer, SimpleRAG
from tests.fakes import FakeLLM, text_response


def test_simple_rag_puts_numbered_sources_in_the_prompt(retriever: Retriever) -> None:
    llm = FakeLLM([text_response("France emits 9 t per person [1].")])
    rag = SimpleRAG(retriever, llm, k=2)

    answer = rag.ask("What is the carbon footprint of France?")

    prompt = llm.calls[0][0][-1]["content"]
    assert "[1] (stats, p. 5)" in prompt
    assert "What is the carbon footprint of France?" in prompt
    assert answer.text == "France emits 9 t per person [1]."
    assert len(answer.sources) == 2
    assert answer.usage.calls == 1


def test_cited_sources_are_parsed_from_the_answer(retriever: Retriever) -> None:
    results = retriever.retrieve("climate", k=4)
    answer = Answer(question="q", text="A [1]. B [2, 4]. C [9].", sources=results)

    assert answer.cited_numbers == {1, 2, 4}  # [9] does not exist and is ignored
    assert [n for n, _ in answer.cited_sources] == [1, 2, 4]

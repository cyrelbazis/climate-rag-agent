from fastapi.testclient import TestClient

from climate_rag.api import create_app
from climate_rag.factory import Mode
from climate_rag.index import Retriever
from climate_rag.llm import LLMError, LLMResponse, Message
from climate_rag.rag import SimpleRAG
from tests.fakes import FakeLLM, text_response


class FailingLLM:
    def chat(self, messages: list[Message], tools: list[Message] | None = None) -> LLMResponse:
        raise LLMError("Mistral API error 503: unavailable")


def client_for(retriever: Retriever, llm: FakeLLM | FailingLLM) -> TestClient:
    assistant = SimpleRAG(retriever, llm, k=2)
    return TestClient(create_app({Mode.SIMPLE: assistant, Mode.AGENT: assistant}))


def test_health(retriever: Retriever) -> None:
    with client_for(retriever, FakeLLM([])) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_with_citations(retriever: Retriever) -> None:
    llm = FakeLLM([text_response("About 9 tonnes per person [1].")])

    with client_for(retriever, llm) as client:
        response = client.post(
            "/ask", json={"question": "Carbon footprint of France?", "mode": "simple"}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "About 9 tonnes per person [1]."
    assert body["citations"][0]["source_id"] == "stats"
    assert body["citations"][0]["page"] == 5
    assert body["llm_calls"] == 1


def test_invalid_request_is_rejected(retriever: Retriever) -> None:
    with client_for(retriever, FakeLLM([])) as client:
        assert client.post("/ask", json={"question": "?"}).status_code == 422
        assert client.post("/ask", json={"question": "Valid?", "mode": "x"}).status_code == 422


def test_llm_failure_returns_bad_gateway(retriever: Retriever) -> None:
    with client_for(retriever, FailingLLM()) as client:
        response = client.post("/ask", json={"question": "Carbon footprint of France?"})

    assert response.status_code == 502
    assert "503" in response.json()["detail"]

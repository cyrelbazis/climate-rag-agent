import json

import httpx
import pytest

from climate_rag.llm import LLMError, MistralClient, ToolCall, parse_response

COMPLETION = {
    "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
}


def client_with(handler: httpx.MockTransport) -> MistralClient:
    return MistralClient("test-key", http_client=httpx.Client(transport=handler), backoff_seconds=0)


def test_sends_model_messages_and_auth_header() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=COMPLETION)

    response = client_with(httpx.MockTransport(handler)).chat([{"role": "user", "content": "Hi"}])

    body = json.loads(seen[0].content)
    assert body["model"] == "mistral-small-latest"
    assert body["messages"] == [{"role": "user", "content": "Hi"}]
    assert "tools" not in body
    assert seen[0].headers["Authorization"] == "Bearer test-key"
    assert response.content == "Hello"
    assert response.usage.total_tokens == 15


def test_retries_on_rate_limit_then_succeeds() -> None:
    statuses = iter([429, 503, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        return httpx.Response(status, json=COMPLETION if status == 200 else {})

    response = client_with(httpx.MockTransport(handler)).chat([{"role": "user", "content": "Hi"}])

    assert response.content == "Hello"


def test_raises_on_client_error_without_retrying() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(401, text="Unauthorized")

    with pytest.raises(LLMError, match="401"):
        client_with(httpx.MockTransport(handler)).chat([{"role": "user", "content": "Hi"}])
    assert len(calls) == 1


def test_parses_tool_calls() -> None:
    data = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "abc123",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"query": "CO2"}'},
                        }
                    ],
                }
            }
        ]
    }

    response = parse_response(data)

    assert response.tool_calls == [ToolCall("abc123", "search", {"query": "CO2"})]
    assert response.to_message()["tool_calls"][0]["function"]["arguments"] == '{"query": "CO2"}'


def test_invalid_tool_arguments_become_empty_dict() -> None:
    call = {"id": "x", "function": {"name": "search", "arguments": "{not json"}}
    data = {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}

    assert parse_response(data).tool_calls[0].arguments == {}


def test_retry_honours_the_retry_after_header(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    monkeypatch.setattr("climate_rag.llm.time.sleep", delays.append)
    responses = iter(
        [httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json=COMPLETION)]
    )

    client_with(httpx.MockTransport(lambda request: next(responses))).chat([])

    assert delays == [7.0]

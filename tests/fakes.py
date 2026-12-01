"""Test doubles: a scripted LLM that records what it receives."""

from climate_rag.llm import LLMResponse, Message, Usage


class FakeLLM:
    """Returns pre-scripted responses in order and records every call."""

    def __init__(self, responses: list[LLMResponse]):
        self._responses = list(responses)
        self.calls: list[tuple[list[Message], list[Message] | None]] = []

    def chat(self, messages: list[Message], tools: list[Message] | None = None) -> LLMResponse:
        self.calls.append(([dict(m) for m in messages], tools))
        if not self._responses:
            raise AssertionError("FakeLLM received more calls than scripted")
        return self._responses.pop(0)


def text_response(content: str, tokens: int = 10) -> LLMResponse:
    return LLMResponse(
        content=content, usage=Usage(prompt_tokens=tokens, completion_tokens=1, calls=1)
    )

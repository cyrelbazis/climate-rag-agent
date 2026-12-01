"""LLM client. The rest of the code depends on the `LLMClient` protocol, not on a vendor SDK."""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from climate_rag.config import Settings

logger = logging.getLogger(__name__)

Message = dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    """Token usage, tracked to compare the cost (and footprint) of each approach."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.calls += other.calls


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    def to_message(self) -> Message:
        """The assistant message to append to the conversation history."""
        message: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in self.tool_calls
            ]
        return message


class LLMClient(Protocol):
    def chat(self, messages: list[Message], tools: list[Message] | None = None) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


class MistralClient:
    """Mistral chat completions API over plain HTTP: one dependency less, and nothing hidden."""

    API_URL = "https://api.mistral.ai/v1/chat/completions"
    RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        api_key: str,
        model: str = "mistral-small-latest",
        temperature: float = 0.0,
        max_retries: int = 6,
        backoff_seconds: float = 1.0,
        http_client: httpx.Client | None = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = http_client or httpx.Client(timeout=60.0)

    def chat(self, messages: list[Message], tools: list[Message] | None = None) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        return parse_response(self._post(payload))

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST with exponential backoff on rate limits (429) and transient server errors."""
        for attempt in range(self.max_retries + 1):
            response = self._http.post(self.API_URL, json=payload, headers=self._headers)
            if response.status_code in self.RETRYABLE_STATUS and attempt < self.max_retries:
                delay = _retry_delay(response, default=self.backoff_seconds * 2**attempt)
                logger.warning(
                    "Mistral API returned %s, retrying in %.1fs", response.status_code, delay
                )
                time.sleep(delay)
                continue
            if response.is_error:
                raise LLMError(f"Mistral API error {response.status_code}: {response.text[:300]}")
            data: dict[str, Any] = response.json()
            return data
        raise LLMError("Unreachable")  # the loop always returns or raises


def _retry_delay(response: httpx.Response, default: float) -> float:
    """Honour the server's Retry-After header (in seconds) when present."""
    try:
        return float(response.headers["Retry-After"])
    except (KeyError, ValueError):
        return default


def parse_response(data: dict[str, Any]) -> LLMResponse:
    """Convert a chat-completions JSON payload into an `LLMResponse`."""
    message = data["choices"][0]["message"]
    tool_calls = [
        ToolCall(
            id=call["id"],
            name=call["function"]["name"],
            arguments=_parse_arguments(call["function"]["arguments"]),
        )
        for call in message.get("tool_calls") or []
    ]
    usage = data.get("usage") or {}
    return LLMResponse(
        content=_text(message.get("content")),
        tool_calls=tool_calls,
        usage=Usage(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            calls=1,
        ),
    )


def _parse_arguments(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("The model produced invalid JSON tool arguments: %r", raw)
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _text(content: str | list[dict[str, Any]] | None) -> str:
    """Message content is usually a string, but can be a list of typed chunks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def build_llm(settings: Settings, model: str | None = None) -> MistralClient:
    if settings.mistral_api_key is None:
        raise LLMError("MISTRAL_API_KEY is not set. Copy .env.example to .env and add your key.")
    return MistralClient(
        settings.mistral_api_key.get_secret_value(), model=model or settings.llm_model
    )

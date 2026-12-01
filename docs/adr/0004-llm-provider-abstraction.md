# ADR 0004 - Mistral behind a minimal LLM interface, called over plain HTTP

- Status: accepted
- Date: 2026-12-01

## Context

The assistant needs a chat model that supports function calling. Mistral is a European provider,
which matters for French organisations sensitive to data sovereignty, and `mistral-small` offers
a good cost/quality ratio for RAG. The choice of provider should nevertheless remain reversible.

## Decision

The application depends on a one-method protocol, `LLMClient.chat(messages, tools)`, which
returns content, tool calls and token usage. `MistralClient` implements it with `httpx` against
the chat-completions endpoint, with exponential backoff on HTTP 429 and 5xx responses. No vendor
SDK is used.

## Consequences

- Switching provider (or using a local model through an OpenAI-compatible server) means writing
  one class; nothing else changes.
- Tests use a scripted `FakeLLM`: the RAG pipeline, the agent loop and the API are tested
  without network access or API key.
- Token usage is tracked per question, which makes the cost of the agent versus the simple
  pipeline measurable (see the evaluation).

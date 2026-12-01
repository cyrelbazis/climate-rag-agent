# ADR 0001 - Build the RAG pipeline and the agent loop without an LLM framework

- Status: accepted
- Date: 2026-12-01

## Context

The goal of this project is to understand how retrieval-augmented generation and tool-using agents
work, and to be able to explain and test every step. Frameworks such as LangChain, LlamaIndex or
LangGraph provide these building blocks, but they hide the prompts, the message format and the
control flow behind several layers of abstraction, and they evolve quickly.

## Decision

Write the pipeline directly in Python: chunking, embedding, exact vector search, prompt assembly
and a minimal ReAct-style tool-calling loop (about 80 lines in `agent.py`). External libraries are
limited to well-scoped tools: `pypdf`, `sentence-transformers`, `numpy`, `pyarrow`, `httpx`.

## Consequences

- Every prompt and every message sent to the LLM is visible and unit-tested with a fake LLM.
- The agent loop is small enough to reason about: termination (step budget), error handling
  (tool errors are returned to the model) and citation numbering are explicit.
- Features that frameworks offer for free (streaming, tracing, many integrations) would have to
  be added by hand. For a production project with a team, LangGraph would be a sensible choice
  for complex multi-agent graphs; the concepts implemented here map directly onto it.

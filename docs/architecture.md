# Architecture

## Overview

```mermaid
flowchart LR
    subgraph Offline["Indexing (climate-rag ingest)"]
        A[sources.toml] --> B[Download PDFs]
        B --> C[Extract page text<br/>pypdf]
        C --> D[Chunk per page<br/>1000 chars, 150 overlap]
        D --> E[Embed<br/>multilingual-e5]
        E --> F[(chunks.parquet<br/>text + vectors)]
    end

    subgraph Online["Question answering"]
        Q[Question] --> M{Mode}
        M -->|simple| S[Retrieve top-k once]
        S --> G[LLM answers with citations]
        M -->|agent| L[LLM with search tool]
        L -->|tool call| R[Retrieve]
        R -->|numbered excerpts| L
        L -->|final answer| O[Answer + cited pages]
        G --> O
    end

    F --> S
    F --> R
```

## The agent loop

```mermaid
sequenceDiagram
    participant U as User
    participant A as RAGAgent
    participant L as LLM (Mistral)
    participant R as Retriever

    U->>A: question
    loop at most max_steps times
        A->>L: messages + search_documents tool
        alt the LLM requests a search
            L-->>A: tool_calls(query, source_id?)
            A->>R: retrieve(query, k, source_id)
            R-->>A: chunks
            A->>A: number new chunks [n]
        else the LLM answers
            L-->>A: final answer citing [n]
            A-->>U: answer, sources, steps, usage
        end
    end
    Note over A,L: Budget exhausted: one last call without tools forces an answer
```

## Modules

| Module | Responsibility |
|---|---|
| `config.py` | Settings from environment variables and `.env` (pydantic-settings) |
| `models.py` | Data classes: `Source`, `Page`, `Chunk`, `SearchResult` |
| `ingestion.py` | Download, PDF text extraction, cleaning, chunking |
| `embeddings.py` | `Embedder` protocol, local E5 model, hashing baseline |
| `index.py` | `VectorIndex` (NumPy + Parquet) and `Retriever` |
| `llm.py` | `LLMClient` protocol and Mistral HTTP client with retries |
| `prompts.py` | All prompts, versioned like code |
| `rag.py` | `SimpleRAG`, `Answer`, citation parsing |
| `agent.py` | `RAGAgent`: tool schema and tool-calling loop |
| `evaluation.py` | Golden set, retrieval metrics, LLM-as-judge |
| `factory.py` | Builds assistants from settings |
| `api.py` / `cli.py` | FastAPI app and Typer CLI |

Dependencies point inwards: `rag`, `agent` and `evaluation` only know the `LLMClient` and
`Embedder` protocols, which is what makes them testable with fakes.

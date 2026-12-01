"""REST API. Run `climate-rag serve`, then open http://localhost:8000/docs."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from climate_rag import __version__
from climate_rag.config import get_settings
from climate_rag.factory import Mode, build_assistant, build_retriever
from climate_rag.llm import LLMError, build_llm
from climate_rag.rag import Answer, Assistant


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
        examples=["Quelle est l'empreinte carbone d'un Français ?"],
    )
    mode: Mode = Mode.AGENT


class Citation(BaseModel):
    number: int
    source_id: str
    page: int
    excerpt: str


class SearchStep(BaseModel):
    tool: str
    arguments: dict[str, Any]
    n_results: int


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    steps: list[SearchStep]
    llm_calls: int
    total_tokens: int
    latency_seconds: float


def to_response(answer: Answer) -> AskResponse:
    return AskResponse(
        answer=answer.text,
        citations=[
            Citation(
                number=number,
                source_id=result.chunk.source_id,
                page=result.chunk.page,
                excerpt=result.chunk.text,
            )
            for number, result in answer.cited_sources
        ],
        steps=[SearchStep(**vars(step)) for step in answer.steps],
        llm_calls=answer.usage.calls,
        total_tokens=answer.usage.total_tokens,
        latency_seconds=round(answer.latency_seconds, 3),
    )


def create_app(assistants: dict[Mode, Assistant] | None = None) -> FastAPI:
    """Application factory. Tests inject fake assistants; production builds the real ones."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if assistants is None:
            # Loaded once at startup: the index and the embedding model are shared by requests.
            settings = get_settings()
            retriever, llm = build_retriever(settings), build_llm(settings)
            app.state.assistants = {m: build_assistant(m, settings, retriever, llm) for m in Mode}
        else:
            app.state.assistants = assistants
        yield

    app = FastAPI(
        title="climate-rag-agent",
        version=__version__,
        description="Cited answers to climate questions, from IPCC reports and French statistics.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> AskResponse:
        # A sync endpoint: FastAPI runs it in a thread pool, so blocking I/O is fine here.
        assistant: Assistant = request.app.state.assistants[body.mode]
        try:
            answer = assistant.ask(body.question)
        except LLMError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        return to_response(answer)

    return app


app = create_app()

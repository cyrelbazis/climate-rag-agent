"""Command-line interface: `climate-rag --help`."""

import logging
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from climate_rag.config import get_settings
from climate_rag.embeddings import HashingEmbedder, load_embedder
from climate_rag.evaluation import (
    ExampleResult,
    LLMJudge,
    evaluate_answers,
    evaluate_retrieval,
    load_golden_set,
    save_results,
    summarize,
)
from climate_rag.factory import Mode, build_assistant, build_retriever
from climate_rag.index import Retriever, VectorIndex
from climate_rag.ingestion import chunk_pages, download_sources, extract_pages, load_sources
from climate_rag.llm import build_llm
from climate_rag.rag import Answer

app = typer.Typer(help="Agentic RAG over IPCC reports and French climate statistics.")
console = Console()

GOLDEN_SET = Path("eval/golden_set.jsonl")


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug logs.")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )
    # Third-party libraries are noisy at INFO level.
    for noisy in ("httpx", "httpx2", "sentence_transformers", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)  # anonymous download notice


@app.command()
def download() -> None:
    """Download the corpus PDFs listed in data/sources.toml."""
    settings = get_settings()
    paths = download_sources(load_sources(settings.sources_manifest), settings.raw_dir)
    console.print(f"[green]{len(paths)} documents in {settings.raw_dir}[/green]")


@app.command()
def ingest(
    embedding_model: str = typer.Option(None, help="Override the embedding model from settings."),
) -> None:
    """Download, parse, chunk and embed the corpus, then save the vector index."""
    settings = get_settings()
    sources = load_sources(settings.sources_manifest)
    paths = download_sources(sources, settings.raw_dir)

    chunks = []
    for source, path in zip(sources, paths, strict=True):
        pages = extract_pages(path, source.id)
        source_chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
        console.print(f"{source.id}: {len(pages)} pages -> {len(source_chunks)} chunks")
        chunks.extend(source_chunks)

    embedder = load_embedder(embedding_model or settings.embedding_model)
    with console.status(f"Embedding {len(chunks)} chunks with {embedder.name}..."):
        index = VectorIndex.build(chunks, embedder)
    index.save(settings.index_path)
    console.print(f"[green]Index with {len(index)} chunks saved to {settings.index_path}[/green]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your question, in French or English."),
    mode: Mode = typer.Option(Mode.AGENT, help="simple: one search; agent: the LLM drives search."),
) -> None:
    """Ask a question and get a cited answer."""
    settings = get_settings()
    with console.status("Loading the index..."):
        assistant = build_assistant(mode, settings)
    with console.status("Thinking..."):
        answer = assistant.ask(question)
    print_answer(answer)


def print_answer(answer: Answer) -> None:
    for step in answer.steps:
        console.print(f"[dim]> {step.tool}({step.arguments}) -> {step.n_results} results[/dim]")
    console.print(Panel(Markdown(answer.text), title="Answer", border_style="green"))
    table = Table("#", "Source", "Page", "Excerpt", title="Cited sources")
    for number, result in answer.cited_sources:
        excerpt = result.chunk.text[:110] + "..."
        table.add_row(str(number), result.chunk.source_id, str(result.chunk.page), excerpt)
    console.print(table)
    console.print(
        f"[dim]{answer.usage.calls} LLM call(s), {answer.usage.total_tokens} tokens, "
        f"{answer.latency_seconds:.1f}s[/dim]"
    )


@app.command("eval-retrieval")
def eval_retrieval(k: int = typer.Option(5, help="Number of chunks retrieved.")) -> None:
    """Compare semantic retrieval with a lexical baseline. Free: no LLM call."""
    settings = get_settings()
    examples = load_golden_set(GOLDEN_SET)
    semantic = build_retriever(settings)
    baseline_embedder = HashingEmbedder()
    baseline = Retriever(
        VectorIndex.build(semantic.index.chunks, baseline_embedder), baseline_embedder
    )

    scores = evaluate_retrieval(
        {"lexical baseline (hashing)": baseline, semantic.embedder.name: semantic}, examples, k
    )
    table = Table("Retriever", f"Evidence recall@{k}", f"MRR@{k}", title="Retrieval evaluation")
    for score in scores:
        table.add_row(score.retriever, f"{score.recall:.0%}", f"{score.mrr:.2f}")
    console.print(table)


@app.command("eval")
def eval_answers(
    mode: list[Mode] = typer.Option(list(Mode), help="Assistant(s) to evaluate."),
    limit: int = typer.Option(0, help="Only evaluate the first N questions (0 = all)."),
) -> None:
    """Evaluate answer quality on the golden set, with an LLM as judge."""
    settings = get_settings()
    examples = load_golden_set(GOLDEN_SET)
    examples = examples[:limit] if limit else examples
    retriever = build_retriever(settings)
    llm = build_llm(settings)
    assistants = [build_assistant(m, settings, retriever, llm) for m in mode]
    judge = LLMJudge(build_llm(settings, model=settings.judge_model or settings.llm_model))

    def show(result: ExampleResult) -> None:
        mark = "[green]OK[/green]" if result.correct else "[red]KO[/red]"
        console.print(f"{mark} {result.assistant:<6} {result.example_id}: {result.judge_reason}")

    results = evaluate_answers(assistants, examples, judge, on_result=show)
    path = Path("eval/results") / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    save_results(results, path)

    table = Table(
        "Assistant", "Accuracy", "Evidence recall", "Cites sources", "LLM calls", "Tokens",
        "Latency", title=f"Answer evaluation ({len(examples)} questions)",
    )  # fmt: skip
    for s in summarize(results):
        table.add_row(
            s.assistant, f"{s.accuracy:.0%}", f"{s.evidence_recall:.0%}", f"{s.citation_rate:.0%}",
            f"{s.avg_llm_calls:.1f}", f"{s.avg_tokens:.0f}", f"{s.avg_latency_seconds:.1f}s",
        )  # fmt: skip
    console.print(table)
    console.print(f"[dim]Detailed results saved to {path}[/dim]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Use 0.0.0.0 to expose the API on the network."),
    port: int = typer.Option(8000),
) -> None:
    """Start the REST API (interactive docs at /docs)."""
    import uvicorn

    uvicorn.run("climate_rag.api:app", host=host, port=port)


if __name__ == "__main__":
    app()

"""Command-line interface: `climate-rag --help`."""

import logging

import typer
from rich.console import Console
from rich.logging import RichHandler

from climate_rag.config import get_settings
from climate_rag.embeddings import load_embedder
from climate_rag.index import VectorIndex
from climate_rag.ingestion import chunk_pages, download_sources, extract_pages, load_sources

app = typer.Typer(help="Agentic RAG over IPCC reports and French climate statistics.")
console = Console()


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Show debug logs.")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False)],
    )
    # Third-party libraries are noisy at INFO level.
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "pypdf"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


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


if __name__ == "__main__":
    app()

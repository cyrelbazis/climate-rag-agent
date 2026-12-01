"""Ingestion: download the corpus, extract the text of each PDF page and split it into chunks."""

import logging
import re
import tomllib
from collections.abc import Iterable
from pathlib import Path

import httpx
from pypdf import PdfReader

from climate_rag.models import Chunk, Page, Source

logger = logging.getLogger(__name__)

# A sentence ends with . ! ? or ; followed by whitespace: good enough for reports, no NLP library.
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+")
_WHITESPACE = re.compile(r"\s+")
# Words hyphenated at the end of a line in the PDF layout: "réchauf- fement" -> "réchauffement"
_LINE_BREAK_HYPHEN = re.compile(r"(\w)-\s+(\w)")


def load_sources(manifest: Path) -> list[Source]:
    """Read the corpus manifest (TOML) into `Source` objects."""
    with manifest.open("rb") as f:
        data = tomllib.load(f)
    return [Source(**entry) for entry in data["sources"]]


def download_sources(sources: Iterable[Source], raw_dir: Path) -> list[Path]:
    """Download every source PDF into `raw_dir`. Files already present are skipped (idempotent)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        for source in sources:
            path = raw_dir / f"{source.id}.pdf"
            if path.exists():
                logger.info("Already downloaded: %s", path.name)
            else:
                logger.info("Downloading %s", source.url)
                response = client.get(source.url)
                response.raise_for_status()
                if not response.content.startswith(b"%PDF"):
                    raise ValueError(f"{source.url} did not return a PDF")
                path.write_bytes(response.content)
            paths.append(path)
    return paths


def clean_text(text: str) -> str:
    """Normalise the raw text extracted from a PDF page."""
    text = _LINE_BREAK_HYPHEN.sub(r"\1\2", text)
    return _WHITESPACE.sub(" ", text).strip()


def extract_pages(pdf_path: Path, source_id: str) -> list[Page]:
    """Extract the cleaned text of every non-empty page of a PDF."""
    reader = PdfReader(pdf_path)
    pages = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        text = clean_text(pdf_page.extract_text() or "")
        if text:
            pages.append(Page(source_id=source_id, number=number, text=text))
    return pages


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into chunks of at most `chunk_size` characters.

    Sentences are packed greedily so that chunks end on sentence boundaries whenever possible.
    Each new chunk starts with the last `overlap` characters of the previous one, so that an idea
    cut at a boundary still appears whole in at least one chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    chunks: list[str] = []
    current = ""
    for sentence in _SENTENCE_BOUNDARY.split(text):
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = f"{_tail(current, overlap)} {sentence}".strip()
        else:
            current = sentence
        # A single sentence longer than a chunk: hard-split it.
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size])
            current = current[chunk_size - overlap :]
    if current:
        chunks.append(current)
    return chunks


def _tail(text: str, size: int) -> str:
    """Last `size` characters of `text`, without a truncated first word."""
    if size == 0:
        return ""
    tail = text[-size:]
    return tail.split(" ", 1)[1] if " " in tail else tail


def chunk_pages(pages: Iterable[Page], chunk_size: int, overlap: int) -> list[Chunk]:
    """Split pages into chunks. Chunks never span two pages, so each one cites exactly one page."""
    chunks = []
    for page in pages:
        for i, text in enumerate(split_text(page.text, chunk_size, overlap)):
            chunk_id = f"{page.source_id}:p{page.number}:c{i}"
            chunks.append(Chunk(id=chunk_id, source_id=page.source_id, page=page.number, text=text))
    return chunks

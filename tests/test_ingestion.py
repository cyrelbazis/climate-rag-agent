import itertools
from pathlib import Path

import pytest

from climate_rag.ingestion import chunk_pages, clean_text, load_sources, split_text
from climate_rag.models import Page

SENTENCES = " ".join(f"Sentence number {i} talks about the climate." for i in range(50))


def test_chunks_respect_max_size() -> None:
    chunks = split_text(SENTENCES, chunk_size=200, overlap=40)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_chunks_end_on_sentence_boundaries() -> None:
    chunks = split_text(SENTENCES, chunk_size=200, overlap=0)

    assert all(chunk.endswith(".") for chunk in chunks)


def test_consecutive_chunks_overlap() -> None:
    chunks = split_text(SENTENCES, chunk_size=200, overlap=60)

    for previous, current in itertools.pairwise(chunks):
        first_words = " ".join(current.split()[:3])
        assert first_words in previous


def test_no_text_is_lost() -> None:
    chunks = split_text(SENTENCES, chunk_size=200, overlap=0)

    assert " ".join(chunks) == SENTENCES


def test_very_long_sentence_is_hard_split() -> None:
    chunks = split_text("x" * 450, chunk_size=200, overlap=20)

    assert all(len(chunk) <= 200 for chunk in chunks)
    assert len(chunks) == 3


def test_short_text_gives_a_single_chunk() -> None:
    assert split_text("Short text.", chunk_size=200, overlap=20) == ["Short text."]


@pytest.mark.parametrize(("chunk_size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters_are_rejected(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("Some text.", chunk_size=chunk_size, overlap=overlap)


def test_clean_text_fixes_pdf_artifacts() -> None:
    raw = "Le réchauf-\nfement   climatique\n\nest  sans équivoque."

    assert clean_text(raw) == "Le réchauffement climatique est sans équivoque."


def test_chunk_pages_keeps_page_metadata() -> None:
    pages = [Page("ipcc", 3, SENTENCES), Page("ipcc", 4, "Another page.")]

    chunks = chunk_pages(pages, chunk_size=200, overlap=0)

    assert {chunk.page for chunk in chunks} == {3, 4}
    assert chunks[0].id == "ipcc:p3:c0"
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_load_sources_reads_the_project_manifest() -> None:
    sources = load_sources(Path("data/sources.toml"))

    assert len(sources) >= 3
    assert all(source.url.startswith("https://") for source in sources)
    assert len({source.id for source in sources}) == len(sources)

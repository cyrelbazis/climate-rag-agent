from rag.answer import format_excerpts


def test_excerpts_are_numbered_with_source_and_page():
    chunks = [
        {"source": "giec", "page": 12, "text": "Il fait chaud."},
        {"source": "ademe", "page": 3, "text": "Les transports émettent."},
    ]
    assert format_excerpts(chunks) == (
        "[1] (giec, p. 12) Il fait chaud.\n\n[2] (ademe, p. 3) Les transports émettent."
    )

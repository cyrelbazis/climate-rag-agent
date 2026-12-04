from rag.chunking import split_text

TEXT = "".join(str(i % 10) for i in range(2500))  # un texte de 2 500 caractères


def test_chunks_are_not_too_long():
    chunks = split_text(TEXT, size=1000, overlap=150)
    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_consecutive_chunks_overlap():
    first, second = split_text(TEXT, size=1000, overlap=150)[:2]
    assert first[-150:] == second[:150]

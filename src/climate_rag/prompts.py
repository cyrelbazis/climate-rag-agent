"""Prompts, kept in one place so that they can be reviewed and versioned like code."""

from collections.abc import Iterable, Sequence

from climate_rag.models import SearchResult, Source

ANSWER_RULES = """\
Answer rules:
- Use ONLY the information in the numbered sources. Never invent facts or numbers.
- Cite every fact with the number of its source in square brackets, e.g. [2] or [1][3].
- If the sources do not contain the answer, say so plainly.
- Answer in the language of the question, concisely (at most about 150 words)."""

SIMPLE_RAG_SYSTEM = f"""\
You are a climate science assistant. You answer questions from excerpts of IPCC reports and
official French climate statistics.

{ANSWER_RULES}"""

AGENT_SYSTEM = """\
You are a climate science assistant. You can search this document collection:
{catalog}

Method:
1. Always search before answering. Split comparative or multi-part questions into several \
focused searches, one per item to compare.
2. When the question refers to a specific report (for example "the 2018 special report" or \
"the synthesis report"), restrict the search to that document with `source_id`. Then keep the \
report name out of the query: describe only the content you look for, otherwise the search \
returns title pages.
3. Write each query in the language of the document you expect to hold the answer: English \
for English documents, French for French ones.
4. If a search returns nothing relevant, rephrase it, try the other language or another document.
5. Stop searching as soon as you have enough evidence: usually one to three searches.

Search results are numbered: cite these numbers.

{rules}"""


def format_catalog(sources: Iterable[Source]) -> str:
    return "\n".join(
        f"- {s.id}: {s.title} ({s.publisher}, {s.year}, in {s.language})" for s in sources
    )


def agent_system_prompt(sources: Iterable[Source]) -> str:
    return AGENT_SYSTEM.format(catalog=format_catalog(sources), rules=ANSWER_RULES)


def format_sources(results: Sequence[SearchResult], numbers: Sequence[int] | None = None) -> str:
    """Render search results as numbered excerpts: `[1] (source-id, p. 12) text...`."""
    numbers = numbers or range(1, len(results) + 1)
    return "\n\n".join(
        f"[{n}] ({r.chunk.source_id}, p. {r.chunk.page}) {r.chunk.text}"
        for n, r in zip(numbers, results, strict=True)
    )

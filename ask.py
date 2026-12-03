"""Poser une question.

    uv run ask.py "ta question"             RAG simple
    uv run ask.py "ta question" --agent     RAG agent
    uv run ask.py "ta question" --no-rag    LLM seul, sans les documents
"""

import re
import sys

from rag import index, pdf
from rag.agent import ask_agent
from rag.answer import ask_llm_only, ask_simple

question = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "--simple"

if mode == "--no-rag":
    answer, excerpts = ask_llm_only(question)
else:
    chunks, vectors = index.load()
    if mode == "--agent":
        answer, excerpts = ask_agent(question, chunks, vectors, pdf.load_sources())
    else:
        answer, excerpts = ask_simple(question, chunks, vectors)

print("\nRéponse :\n" + answer)

cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})  # les numéros [n] cités
if cited:
    print("\nSources citées :")
for n in cited:
    if n <= len(excerpts):
        chunk = excerpts[n - 1]
        print(f"[{n}] {chunk['source']}, page {chunk['page']} : {chunk['text'][:90]}...")

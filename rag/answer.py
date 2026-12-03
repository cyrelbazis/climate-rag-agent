"""Étape 5 : répondre. Sans RAG (le LLM seul) ou avec RAG (on lui donne les extraits trouvés)."""

from rag import index, llm

RULES = """Tu es un assistant sur le climat. Tu réponds à partir d'extraits des rapports du GIEC
et des statistiques officielles françaises.
- Utilise UNIQUEMENT les extraits numérotés. N'invente jamais de fait ni de chiffre.
- Cite chaque fait avec le numéro de son extrait entre crochets, par exemple [2].
- Si les extraits ne contiennent pas la réponse, dis-le clairement.
- Réponds dans la langue de la question, en 150 mots maximum."""


def format_excerpts(chunks, start=1):
    """Numérote les extraits pour le LLM : [1] (source, p. 12) texte..."""
    return "\n\n".join(
        f"[{n}] ({chunk['source']}, p. {chunk['page']}) {chunk['text']}"
        for n, chunk in enumerate(chunks, start=start)
    )


def ask_llm_only(question):
    """Sans RAG : le LLM répond avec ce qu'il a appris, sans document."""
    message = llm.chat([{"role": "user", "content": question}])
    return message["content"], []


def ask_simple(question, chunks, vectors, k=5):
    """RAG simple : une recherche avec la question, puis un seul appel au LLM."""
    found = index.search(index.embed_query(question), vectors, chunks, k)
    messages = [
        {"role": "system", "content": RULES},
        {"role": "user", "content": f"Extraits :\n{format_excerpts(found)}\n\nQuestion : {question}"},
    ]
    return llm.chat(messages)["content"], found

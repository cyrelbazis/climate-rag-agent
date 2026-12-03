"""Le mode agent : on donne au LLM un outil de recherche, et il décide quoi chercher et combien de fois."""

import json

from rag import index, llm
from rag.answer import RULES, format_excerpts

# La description de l'outil, envoyée au LLM. Il ne l'exécute pas : il demande à notre code de le faire.
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Cherche les extraits les plus pertinents dans les documents sur le climat.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Ce qu'on cherche."},
                "source": {"type": "string", "description": "Facultatif : l'id d'un seul document."},
            },
            "required": ["query"],
        },
    },
}

METHOD = """Méthode :
1. Cherche toujours avant de répondre.
2. Si la question compare plusieurs choses, fais une recherche par chose.
3. Si la question vise un document précis, utilise `source`.
4. Écris la recherche dans la langue du document : anglais pour un document en anglais.
5. Arrête de chercher dès que tu as assez d'informations."""


def ask_agent(question, chunks, vectors, sources, max_steps=5):
    catalog = "\n".join(f"- {s['id']} : {s['title']} ({s['year']}, en {s['language']})" for s in sources)
    system = f"{RULES}\n\nTu peux chercher dans ces documents :\n{catalog}\n\n{METHOD}"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    source_ids = [s["id"] for s in sources]
    found = []  # tous les extraits trouvés, dans l'ordre de leur numéro

    for _ in range(max_steps):  # au plus 5 tours : l'agent ne peut pas tourner sans fin
        message = llm.chat(messages, tools=[SEARCH_TOOL])
        messages.append(message)
        if not message.get("tool_calls"):  # pas de demande de recherche : c'est la réponse finale
            return message["content"], found

        for call in message["tool_calls"]:  # le LLM demande une ou plusieurs recherches
            args = json.loads(call["function"]["arguments"])
            source = args.get("source") if args.get("source") in source_ids else None
            print(f"> search_documents({args})")
            results = index.search(index.embed_query(args["query"]), vectors, chunks, 5, source)
            messages.append({
                "role": "tool",
                "name": "search_documents",
                "content": format_excerpts(results, start=len(found) + 1),
                "tool_call_id": call["id"],
            })
            found += results

    return "Pas de réponse après 5 recherches.", found

"""L'indexation, à lancer une seule fois : PDF -> texte -> chunks -> vecteurs -> fichiers.

    uv run ingest.py
"""

from rag import chunking, index, pdf

chunks = []
for source in pdf.load_sources():
    path = pdf.download(source)
    pages = pdf.extract_pages(path)
    for page_number, text in pages:
        for piece in chunking.split_text(text):
            chunks.append({"source": source["id"], "page": page_number, "text": piece})
    print(f"{source['id']} : {len(pages)} pages")

print(f"{len(chunks)} chunks, calcul des vecteurs...")
vectors = index.embed_documents([chunk["text"] for chunk in chunks])
index.save(chunks, vectors)
print(f"Index enregistré dans data/index/ : {vectors.shape[0]} vecteurs de {vectors.shape[1]} nombres")

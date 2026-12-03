"""Étape 3 : couper le texte en morceaux (chunks) qui se chevauchent."""


def split_text(text, size=1000, overlap=150):
    """Coupe le texte en morceaux de `size` caractères.

    Chaque morceau reprend les `overlap` derniers caractères du précédent :
    une idée coupée à la frontière reste entière dans au moins un morceau.
    """
    chunks = []
    start = 0
    while True:
        chunks.append(text[start : start + size])
        if start + size >= len(text):  # on a atteint la fin du texte
            return chunks
        start += size - overlap

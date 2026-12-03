"""Étape 2 : récupérer les PDF et en extraire le texte, page par page."""

import tomllib
from pathlib import Path

import httpx
from pypdf import PdfReader


def load_sources(path="data/sources.toml"):
    """La liste des documents : id, titre, année, langue, adresse du PDF."""
    with open(path, "rb") as f:
        return tomllib.load(f)["sources"]


def download(source, folder="data/raw"):
    """Télécharge le PDF s'il n'est pas déjà là, et renvoie son chemin."""
    path = Path(folder) / f"{source['id']}.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(source["url"], follow_redirects=True, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path


def extract_pages(pdf_path):
    """Renvoie la liste des pages avec du texte : [(numéro de page, texte), ...]."""
    pages = []
    for number, page in enumerate(PdfReader(pdf_path).pages, start=1):
        text = " ".join((page.extract_text() or "").split())  # retire les espaces en trop
        if text:  # une page sans texte (que des images) est sautée
            pages.append((number, text))
    return pages

"""Étape 1 : parler au LLM (Mistral). Un LLM, c'est une API : on envoie du JSON, on reçoit du JSON."""

import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()  # lit la clé MISTRAL_API_KEY dans le fichier .env

API_URL = "https://api.mistral.ai/v1/chat/completions"
MODEL = "mistral-small-latest"


def chat(messages, tools=None):
    """Envoie la conversation au LLM et renvoie son message de réponse."""
    payload = {"model": MODEL, "messages": messages, "temperature": 0}
    if tools:
        payload["tools"] = tools
    headers = {"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"}

    for _ in range(3):
        response = httpx.post(API_URL, json=payload, headers=headers, timeout=60)
        if response.status_code != 429:  # 429 = trop de requêtes : on attend et on réessaie
            break
        time.sleep(2)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]

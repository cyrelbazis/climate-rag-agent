# climate-rag

Un RAG simple qui répond aux questions sur le climat **uniquement** à partir des rapports du GIEC
et des statistiques officielles françaises, en citant la page de chaque information.

J'ai construit ce projet pour comprendre comment fonctionne un RAG, brique par brique, sans framework.

## Vue d'ensemble

```mermaid
flowchart LR
    subgraph Offline["Indexation (ingest.py, une seule fois)"]
        A[sources.toml] --> B[Télécharger les PDF]
        B --> C[Extraire le texte par page<br/>pypdf]
        C --> D[Découper en chunks<br/>1000 caractères, 150 de chevauchement]
        D --> E[Transformer en vecteurs<br/>multilingual-e5]
        E --> F[(chunks.json + vectors.npy)]
    end

    subgraph Online["Réponse à une question (ask.py)"]
        Q[Question] --> M{Mode}
        M -->|simple| S[Chercher les 5 chunks<br/>les plus proches]
        S --> G[Le LLM répond en citant les extraits]
        M -->|agent| L[LLM avec un outil de recherche]
        L -->|demande une recherche| R[Chercher]
        R -->|extraits numérotés| L
        L -->|réponse finale| O[Réponse + pages citées]
        G --> O
    end

    F --> S
    F --> R
```

## Les documents

| id | Document | Langue |
|---|---|---|
| `ipcc-ar6-syr-spm` | GIEC, rapport de synthèse 2023, résumé pour les décideurs | anglais |
| `ipcc-sr15-spm-fr` | GIEC, rapport spécial 1,5 °C (2018), résumé pour les décideurs | français |
| `ipcc-ar6-wg1-summary-for-all-fr` | GIEC, groupe de travail I (2021), résumé pour tous | français |
| `chiffres-cles-climat-2024` | Chiffres clés du climat 2024 (ministère de la Transition écologique, I4CE) | français |

## Le code

```
rag/
  llm.py        1. parler au LLM (Mistral)
  pdf.py        2. télécharger les PDF et extraire le texte page par page
  chunking.py   3. couper le texte en morceaux qui se chevauchent
  index.py      4. transformer les morceaux en vecteurs et chercher les plus proches
  answer.py     5. répondre : sans RAG, ou avec RAG (mode simple)
  agent.py         le mode agent : le LLM décide lui-même quoi chercher
ingest.py       lance l'indexation
ask.py          pose une question
tests/          quelques tests
```

## Lancer le projet

Il faut [uv](https://docs.astral.sh/uv/) et une [clé Mistral](https://console.mistral.ai/api-keys).

```bash
git clone https://github.com/cyrelbazis/climate-rag-agent.git
cd climate-rag-agent
echo "MISTRAL_API_KEY=ta_clé" > .env     # la clé reste sur ton ordinateur
uv run ingest.py                         # une seule fois : PDF -> index
```

Poser une question :

```bash
uv run ask.py "Quelle est l'empreinte carbone d'un Français ?"            # RAG simple
uv run ask.py "Quelle est l'empreinte carbone d'un Français ?" --no-rag   # LLM seul, sans documents
uv run ask.py "Selon le rapport de synthèse du GIEC de 2023, quand le réchauffement atteindra-t-il 1,5 °C ?" --agent
```

Lancer les tests :

```bash
uv run pytest
```

## Limites et prochaines étapes

- Les tableaux des PDF sont lus comme du texte à plat : leurs colonnes sont perdues.
- Les chunks sont coupés à un nombre fixe de caractères, parfois au milieu d'un mot.
- Pas encore d'évaluation chiffrée : il faudrait un jeu de questions avec les bonnes réponses.
- Pas de mémoire de conversation : chaque question est indépendante.

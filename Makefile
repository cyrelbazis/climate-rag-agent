.PHONY: install install-local lint format typecheck test check download ingest eval serve docker-build

install:          ## Install the project with dev tools (no local embedding model)
	uv sync

install-local:    ## Install everything, including the local embedding model (PyTorch)
	uv sync --extra local
	uv run pre-commit install

lint:
	uv run ruff check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy src

test:
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck test   ## Everything CI runs
	uv run ruff format --check .

download:         ## Download the corpus PDFs listed in data/sources.toml
	uv run climate-rag download

ingest:           ## Parse, chunk, embed and index the corpus
	uv run climate-rag ingest

eval:             ## Run the evaluation on the golden set
	uv run climate-rag eval

serve:            ## Start the REST API on http://localhost:8000/docs
	uv run climate-rag serve

docker-build:
	docker build -t climate-rag-agent .

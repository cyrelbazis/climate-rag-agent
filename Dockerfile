# syntax=docker/dockerfile:1
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. Dependencies only: this layer stays cached as long as the lock file does not change.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra local --no-install-project

# 2. Application code.
COPY src ./src
COPY data/sources.toml ./data/sources.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra local

# 3. Run as an unprivileged user. The code and the venv stay owned by root (read-only for the
#    app), which also avoids a `chown -R` layer that would duplicate the whole venv.
RUN useradd --create-home app
USER app
ENV HF_HOME=/home/app/.cache/huggingface

EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# The vector index is mounted at runtime (see README): data is not baked into the image.
CMD ["uvicorn", "climate_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]

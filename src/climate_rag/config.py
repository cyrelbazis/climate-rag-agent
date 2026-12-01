"""Application settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All tunable parameters in one place (12-factor style configuration)."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Secret: SecretStr keeps the key out of logs and reprs.
    mistral_api_key: SecretStr | None = Field(default=None, validation_alias="MISTRAL_API_KEY")
    llm_model: str = "mistral-small-latest"
    judge_model: str | None = None  # LLM-as-judge for the evaluation; defaults to llm_model
    embedding_model: str = "intfloat/multilingual-e5-small"

    data_dir: Path = Path("data")
    top_k: int = Field(default=5, ge=1, le=50)
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=150, ge=0)
    agent_max_steps: int = Field(default=5, ge=1, le=20)

    @property
    def sources_manifest(self) -> Path:
        return self.data_dir / "sources.toml"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def index_path(self) -> Path:
        return self.data_dir / "index" / "chunks.parquet"


@lru_cache
def get_settings() -> Settings:
    return Settings()

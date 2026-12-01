import pytest

from climate_rag.config import Settings


def test_defaults_are_sensible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.chunk_overlap < settings.chunk_size
    assert settings.index_path.suffix == ".parquet"
    assert settings.mistral_api_key is None


def test_api_key_is_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "super-secret")
    settings = Settings(_env_file=None)  # type: ignore[call-arg]

    assert settings.mistral_api_key is not None
    assert settings.mistral_api_key.get_secret_value() == "super-secret"
    assert "super-secret" not in repr(settings)

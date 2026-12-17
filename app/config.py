"""Configuración centralizada a partir de variables de entorno."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OpenAI
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536

    # PostgreSQL
    database_url: str = "postgresql://fincore:fincore_pass@localhost:5432/fincore"
    readonly_database_url: str = (
        "postgresql://fincore_reader:fincore_reader_pass@localhost:5432/fincore"
    )

    # RAG
    policies_path: str = "data/politicas_credito.txt"
    rag_top_k: int = 5
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Text-to-SQL
    sql_max_rows: int = 200
    sql_timeout_ms: int = 5000
    sql_max_retries: int = 2

    @property
    def openai_configured(self) -> bool:
        key = self.openai_api_key.strip()
        return bool(key) and not key.startswith("sk-your")


@lru_cache
def get_settings() -> Settings:
    return Settings()

"""Configuración centralizada a partir de variables de entorno."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Proveedor de IA: "openai" o "gemini"
    llm_provider: Literal["openai", "gemini"] = "openai"

    # OpenAI
    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # Google Gemini
    google_api_key: str = ""
    gemini_llm_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Dimensión de la columna vector(1536). Gemini se solicita con output_dimensionality=1536
    # para compartir el mismo esquema que text-embedding-3-small.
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

    @property
    def gemini_configured(self) -> bool:
        key = self.google_api_key.strip()
        return bool(key) and not key.startswith("your-")

    @property
    def llm_configured(self) -> bool:
        return self.gemini_configured if self.llm_provider == "gemini" else self.openai_configured

    @property
    def active_llm_model(self) -> str:
        return self.gemini_llm_model if self.llm_provider == "gemini" else self.llm_model

    @property
    def active_embedding_model(self) -> str:
        return self.gemini_embedding_model if self.llm_provider == "gemini" else self.embedding_model

    @property
    def api_key_env_name(self) -> str:
        return "GOOGLE_API_KEY" if self.llm_provider == "gemini" else "OPENAI_API_KEY"


@lru_cache
def get_settings() -> Settings:
    return Settings()

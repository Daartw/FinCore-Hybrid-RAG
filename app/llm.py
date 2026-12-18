"""
Fábrica de modelos: abstrae el proveedor de IA (OpenAI o Google Gemini).

El resto del sistema sólo usa las interfaces de LangChain (BaseChatModel y
Embeddings), por lo que cambiar de proveedor es sólo cambiar LLM_PROVIDER.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from app.config import get_settings


class GeminiEmbeddings(Embeddings):
    """
    Embeddings de Gemini vía SDK oficial google-genai.

    Se fija output_dimensionality para que coincida con la columna vector(N) de
    pgvector, y se usa el task_type adecuado para documentos y consultas.
    """

    _BATCH = 100  # máximo de textos por request de embedContent

    def __init__(self, model: str, api_key: str, dimensions: int) -> None:
        from google import genai

        self.model = model
        self.dimensions = dimensions
        self._client = genai.Client(api_key=api_key)

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._BATCH):
            result = self._client.models.embed_content(
                model=self.model,
                contents=texts[i : i + self._BATCH],
                config=types.EmbedContentConfig(
                    task_type=task_type, output_dimensionality=self.dimensions
                ),
            )
            vectors.extend(list(e.values) for e in result.embeddings)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


@lru_cache
def get_chat_model() -> BaseChatModel:
    s = get_settings()
    if s.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=s.gemini_llm_model,
            google_api_key=s.google_api_key,
            temperature=0,
            max_retries=2,
            timeout=60,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=s.llm_model, temperature=0, api_key=s.openai_api_key, timeout=60, max_retries=2
    )


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    if s.llm_provider == "gemini":
        return GeminiEmbeddings(s.gemini_embedding_model, s.google_api_key, s.embedding_dim)

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=s.embedding_model, api_key=s.openai_api_key)

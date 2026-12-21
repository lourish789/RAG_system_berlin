"""Gemini embeddings shared by ingestion (vector_storage.py) and querying (app.py).

Both sides must use the same model and dimension, or Pinecone either rejects the
query (dimension mismatch) or returns meaningless matches (different models).
"""
import logging
import os
from typing import List, Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# embedding-001 was shut down on the Gemini API on 2025-10-30.
# gemini-embedding-001 is supported until 2028 and can output any size the
# index needs (768, 1024, 1536 or 3072 are typical).
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"

# Per request, so a stalled call fails instead of hanging start-up forever.
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "30")) * 1000

# The Gemini API accepts at most 100 texts per embedding request.
MAX_BATCH = 100


def embedding_model_name() -> str:
    return os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def gemini_api_key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def make_client(api_key: str) -> genai.Client:
    """google-genai client (google-generativeai reached end of life in 2025)."""
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))


class EmbeddingService:
    """Embeds text with Gemini at a fixed output dimension."""

    def __init__(
        self,
        google_api_key: str,
        dimension: int,
        model: Optional[str] = None,
        client: Optional[genai.Client] = None,
    ):
        self.model = model or embedding_model_name()
        self.dimension = int(dimension)
        self.client = client or make_client(google_api_key)
        logger.info("Initializing Gemini embeddings: %s @ %d dims", self.model, self.dimension)
        test = self.embed_single("test")
        if len(test) != self.dimension:
            raise ValueError(
                f"{self.model} returned {len(test)} dims, index expects {self.dimension}"
            )
        logger.info("✓ Embeddings initialized. Dimension: %d", len(test))

    def _embed(self, texts: List[str], task_type: str) -> List[List[float]]:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), MAX_BATCH):
            result = self.client.models.embed_content(
                model=self.model,
                contents=texts[start:start + MAX_BATCH],
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension,
                ),
            )
            vectors.extend(list(e.values) for e in result.embeddings)
        return vectors

    def embed_single(self, text: str) -> List[float]:
        """Embed a search query."""
        if not text or not text.strip():
            raise ValueError("Empty text provided for embedding")
        try:
            return self._embed([text[:8000]], "RETRIEVAL_QUERY")[0]
        except Exception as e:
            logger.error(f"Embedding error for text: {text[:50]}... - {e}")
            raise

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for storage."""
        try:
            return self._embed([t[:8000] for t in texts], "RETRIEVAL_DOCUMENT")
        except Exception as e:
            logger.error(f"Batch embedding error: {e}")
            raise

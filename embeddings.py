"""Gemini embeddings shared by ingestion (vector_storage.py) and querying (app.py).

Both sides must use the same model and dimension, or Pinecone either rejects the
query (dimension mismatch) or returns meaningless matches (different models).
"""
import logging
import os
from typing import List, Optional

import google.generativeai as genai

logger = logging.getLogger(__name__)

# embedding-001 was shut down on the Gemini API on 2025-10-30.
# gemini-embedding-001 is supported until 2028 and can output any size the
# index needs (768, 1024, 1536 or 3072 are typical).
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"


def embedding_model_name() -> str:
    return os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def gemini_api_key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


class EmbeddingService:
    """Embeds text with Gemini at a fixed output dimension."""

    def __init__(self, google_api_key: str, dimension: int, model: Optional[str] = None):
        self.model = model or embedding_model_name()
        self.dimension = int(dimension)
        genai.configure(api_key=google_api_key)
        logger.info("Initializing Gemini embeddings: %s @ %d dims", self.model, self.dimension)
        test = self.embed_single("test")
        if len(test) != self.dimension:
            raise ValueError(
                f"{self.model} returned {len(test)} dims, index expects {self.dimension}"
            )
        logger.info("✓ Embeddings initialized. Dimension: %d", len(test))

    def _embed(self, content, task_type: str):
        result = genai.embed_content(
            model=self.model,
            content=content,
            task_type=task_type,
            output_dimensionality=self.dimension,
        )
        return result["embedding"]

    def embed_single(self, text: str) -> List[float]:
        """Embed a search query."""
        if not text or not text.strip():
            raise ValueError("Empty text provided for embedding")
        try:
            return list(self._embed(text[:8000], "retrieval_query"))
        except Exception as e:
            logger.error(f"Embedding error for text: {text[:50]}... - {e}")
            raise

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed documents for storage."""
        try:
            return [list(v) for v in self._embed([t[:8000] for t in texts], "retrieval_document")]
        except Exception as e:
            logger.error(f"Batch embedding error: {e}")
            raise

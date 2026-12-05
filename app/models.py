"""Local ML models, loaded lazily once per process (first call downloads them from Hugging Face).

* Embeddings: BAAI/bge-small-en-v1.5 (384 dims) through LlamaIndex's HuggingFaceEmbedding, so the same
  object is used by the LlamaIndex ingestion pipeline and by our query-time vector search.
* Reranker: BAAI/bge-reranker-base, a cross-encoder that reads (query, chunk) pairs together and
  scores relevance more accurately than comparing two independent embeddings.
"""

from __future__ import annotations

import threading
from functools import lru_cache

from app.config import get_settings

_lock = threading.Lock()

# bge models are trained with this prefix on the query side (not on documents).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_embed_model():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    s = get_settings()
    with _lock:
        return HuggingFaceEmbedding(
            model_name=s.embed_model,
            query_instruction=BGE_QUERY_INSTRUCTION,
            normalize=True,
            embed_batch_size=32,
            device="cpu",
        )


@lru_cache
def get_reranker():
    from sentence_transformers import CrossEncoder

    s = get_settings()
    with _lock:
        # 256 tokens: ~2x faster than 512 on CPU; reranker inputs are de-duplicated windows (see retrieval.py).
        return CrossEncoder(s.rerank_model, max_length=256, device="cpu")


def embed_query(text: str) -> list[float]:
    return get_embed_model().get_query_embedding(text)


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embed_model().get_text_embedding_batch(texts)

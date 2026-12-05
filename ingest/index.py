"""Embed chunks and store them in pgvector through LlamaIndex.

LlamaIndex owns the vector table (`data_log_chunks`: text, metadata_ JSONB, node_id, embedding) via
PGVectorStore, and an IngestionPipeline runs the embedding step. We add our own full-text column to
the same table afterwards (app/db.py: CHUNKS_SETUP), so vector and keyword search read the same rows.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import psycopg

from app.config import get_settings
from app.db import CHUNKS_SETUP, CHUNKS_TABLE, SCHEMA_LOCK_ID
from app.models import get_embed_model
from ingest.chunking import Chunk

log = logging.getLogger(__name__)


@lru_cache
def get_vector_store():
    from llama_index.vector_stores.postgres import PGVectorStore

    s = get_settings()
    return PGVectorStore.from_params(
        connection_string=s.sqlalchemy_url,
        async_connection_string=s.sqlalchemy_async_url,
        table_name="log_chunks",
        embed_dim=s.embed_dim,
        use_jsonb=True,
        hybrid_search=False,  # we build our own tsvector column so exact error codes tokenize well
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )


_ready = False


def ensure_chunks_table() -> None:
    """Create the LlamaIndex table (if missing) and add our full-text column and indexes."""
    global _ready
    if _ready:
        return
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (SCHEMA_LOCK_ID,))  # see app/db.py init_schema_sync
        try:
            get_vector_store()._initialize()  # PGVectorStore creates its table lazily; force it to extend it
            conn.execute(CHUNKS_SETUP)
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (SCHEMA_LOCK_ID,))
    _ready = True


def chunks_to_nodes(chunks: list[Chunk]):
    from llama_index.core.schema import TextNode

    nodes = []
    for c in chunks:
        meta = c.metadata()
        nodes.append(TextNode(
            id_=c.node_id,
            text=c.text,
            metadata=meta,
            # Only the log text is embedded; metadata is stored but not mixed into the vector.
            excluded_embed_metadata_keys=list(meta),
            excluded_llm_metadata_keys=list(meta),
        ))
    return nodes


def delete_chunks(node_ids: list[str]) -> None:
    if not node_ids:
        return
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute(f"DELETE FROM {CHUNKS_TABLE} WHERE node_id = ANY(%s)", (node_ids,))


def delete_log_set_chunks(log_set: str) -> None:
    ensure_chunks_table()
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute(f"DELETE FROM {CHUNKS_TABLE} WHERE metadata_->>'log_set' = %s", (log_set,))


def index_chunks(chunks: list[Chunk]) -> int:
    """Embed and upsert chunks (delete-then-insert by deterministic node id, so re-runs don't duplicate)."""
    if not chunks:
        return 0
    from llama_index.core.ingestion import IngestionPipeline

    ensure_chunks_table()
    nodes = chunks_to_nodes(chunks)
    delete_chunks([n.node_id for n in nodes])
    pipeline = IngestionPipeline(transformations=[get_embed_model()], vector_store=get_vector_store())
    pipeline.run(nodes=nodes, show_progress=False)
    return len(nodes)

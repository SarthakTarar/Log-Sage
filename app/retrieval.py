"""Hybrid retrieval over log chunks: vector search + keyword search -> reciprocal rank fusion -> reranker.

Why both searches:
  * Vector search (bge-small embeddings, cosine distance, HNSW index) finds lines that *mean* the same
    thing as the question even with different words ("disk died" ~ "I/O error on device").
  * Keyword search (PostgreSQL full-text, tsvector + GIN index) finds exact tokens the embedding model
    blurs: error codes, exception class names, block ids, IP addresses.

Reciprocal rank fusion merges the two ranked lists without having to compare their incompatible scores:
    rrf(d) = sum over lists of 1 / (k + rank_in_list(d)),  k = 60
Then a cross-encoder reranker re-scores the top 20 fused candidates and we keep the best 5.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import asdict, dataclass, field

from app.config import get_settings
from app.db import CHUNKS_TABLE, fetch_all
from app.models import embed_query, get_reranker
from ingest.chunking import render_chunk
from ingest.parse import make_template

log = logging.getLogger(__name__)

RRF_K = 60
ID_BOOST = 10.0  # keyword-score bonus for windows containing an identifier from the question

_STOPWORDS = set("""
a an and are as at be been by can could did do does for from had has have how i in into is it its me my
not of on or our should so than that the their them then there these this those to was we were what
when where which who why will with would you your please tell show find explain happened happen
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.$:/\-]*[A-Za-z0-9_]|[A-Za-z0-9_]")


@dataclass
class Hit:
    chunk_id: str
    log_set: str
    text: str
    event_ids: list[str]
    metadata: dict = field(default_factory=dict)
    vector_rank: int | None = None
    keyword_rank: int | None = None
    vector_score: float | None = None
    keyword_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    id_match: bool = False  # contains an identifier from the question (block id, IP, session id...)

    def rendered(self) -> str:
        return render_chunk(self.text, self.event_ids)

    def brief(self) -> dict:
        d = asdict(self)
        d.pop("metadata")
        d.pop("text")
        return d


@dataclass
class SearchResult:
    query: str
    hits: list[Hit]
    candidates: list[Hit]
    timings_ms: dict
    reranked: bool


def keyword_terms(query: str) -> list[str]:
    terms = []
    for tok in _TOKEN_RE.findall(query):
        if tok.lower() in _STOPWORDS or len(tok) < 2:
            continue
        terms.append(tok)
    return list(dict.fromkeys(terms))[:16]


def _row_to_hit(row: dict) -> Hit:
    meta = row["metadata_"] or {}
    return Hit(
        chunk_id=meta.get("chunk_id", str(row.get("node_id"))),
        log_set=meta.get("log_set", ""),
        text=row["text"],
        event_ids=list(meta.get("event_ids", [])),
        metadata=meta,
    )


async def vector_search(query: str, log_set: str, k: int = 20) -> list[Hit]:
    emb = await asyncio.to_thread(embed_query, query)
    vec = "[" + ",".join(f"{x:.6f}" for x in emb) + "]"
    rows = await fetch_all(
        f"""SELECT node_id, text, metadata_, 1 - (embedding <=> %s::vector) AS score
            FROM {CHUNKS_TABLE}
            WHERE metadata_->>'log_set' = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s""",
        (vec, log_set, vec, k))
    hits = []
    for rank, row in enumerate(rows, start=1):
        h = _row_to_hit(row)
        h.vector_rank, h.vector_score = rank, float(row["score"])
        hits.append(h)
    return hits


def identifier_terms(terms: list[str]) -> list[str]:
    """Terms that look like identifiers (block ids, IPs, session ids, hosts, exception classes): they contain
    a digit, or internal punctuation like java.io.IOException. Rare by nature, so a match is a strong signal."""
    return [t for t in terms if re.search(r"\d", t) or (len(t) > 4 and re.search(r"\w[._:$/-]\w", t))]


async def keyword_search(query: str, log_set: str, k: int = 20) -> list[Hit]:
    terms = keyword_terms(query)
    if not terms:
        return []
    ids = identifier_terms(terms)
    # OR together one plainto_tsquery per term: a question rarely has every word in one chunk.
    tsq = " || ".join(["plainto_tsquery('simple', %s)"] * len(terms))
    # ts_rank has no IDF: common words ("block", "DataNode") match almost every window and would bury the one
    # window containing the exact block id. Identifier matches get a large boost so they rank first.
    idq = " || ".join(["plainto_tsquery('simple', %s)"] * len(ids)) if ids else "NULL::tsquery"
    rows = await fetch_all(
        f"""WITH q AS (SELECT ({tsq}) AS query, ({idq}) AS idq)
            SELECT node_id, text, metadata_,
                   ts_rank_cd(fts, q.query)
                   + CASE WHEN q.idq IS NOT NULL AND fts @@ q.idq THEN %s * (1 + ts_rank_cd(fts, q.idq)) ELSE 0 END
                   AS score
            FROM {CHUNKS_TABLE}, q
            WHERE metadata_->>'log_set' = %s AND fts @@ q.query
            ORDER BY score DESC
            LIMIT %s""",
        (*terms, *ids, ID_BOOST, log_set, k))
    hits = []
    for rank, row in enumerate(rows, start=1):
        h = _row_to_hit(row)
        h.keyword_rank, h.keyword_score = rank, float(row["score"])
        h.id_match = h.keyword_score >= ID_BOOST
        hits.append(h)
    return hits


def reciprocal_rank_fusion(vector_hits: list[Hit], keyword_hits: list[Hit], k: int = RRF_K,
                           limit: int = 20) -> list[Hit]:
    merged: dict[str, Hit] = {}
    for h in vector_hits:
        merged[h.chunk_id] = h
        h.rrf_score = 1.0 / (k + h.vector_rank)
    for h in keyword_hits:
        # A window holding an exact identifier from the question is the strongest signal we have, but plain
        # RRF gives it only 1/(k+rank) from one list, less than a window ranked mid-way by both lists.
        # The bonus 2/(k+1) lifts identifier matches above every window that lacks one.
        bonus = 2.0 / (k + 1) if h.id_match else 0.0
        if h.chunk_id in merged:
            m = merged[h.chunk_id]
            m.keyword_rank, m.keyword_score, m.id_match = h.keyword_rank, h.keyword_score, h.id_match
            m.rrf_score += 1.0 / (k + h.keyword_rank) + bonus
        else:
            h.rrf_score = 1.0 / (k + h.keyword_rank) + bonus
            merged[h.chunk_id] = h
    return sorted(merged.values(), key=lambda h: h.rrf_score, reverse=True)[:limit]


def rerank_text(text: str) -> str:
    """A chunk without repeated line templates. Log windows are very repetitive, and the cross-encoder
    only reads 256 tokens, so keeping the first line of each distinct template packs more signal in."""
    seen, out = set(), []
    for line in text.split("\n"):
        tid = make_template(line.split(": ", 1)[-1])[0]
        if tid not in seen:
            seen.add(tid)
            out.append(line)
    return "\n".join(out)


def rerank(query: str, hits: list[Hit], top_k: int = 5) -> list[Hit]:
    """Score (query, chunk) pairs with the cross-encoder. Scores are probabilities in 0-1."""
    if not hits:
        return []
    model = get_reranker()
    scores = model.predict([(query, rerank_text(h.text)) for h in hits], batch_size=20, show_progress_bar=False)
    for h, s in zip(hits, scores, strict=True):
        h.rerank_score = float(s)
    return sorted(hits, key=lambda h: h.rerank_score, reverse=True)[:top_k]


async def hybrid_search(query: str, log_set: str, top_k: int | None = None,
                        use_reranker: bool | None = None) -> SearchResult:
    s = get_settings()
    top_k = top_k or s.final_top_k
    use_reranker = s.reranker_enabled if use_reranker is None else use_reranker
    t0 = time.perf_counter()
    vec, kw = await asyncio.gather(
        vector_search(query, log_set, s.hybrid_candidates),
        keyword_search(query, log_set, s.hybrid_candidates))
    t1 = time.perf_counter()
    fused = reciprocal_rank_fusion(vec, kw, limit=s.hybrid_candidates)
    if use_reranker and fused:
        final = await asyncio.to_thread(rerank, query, list(fused), top_k)
        # The cross-encoder reads only 256 tokens of a window and can demote the one window holding the exact
        # identifier asked about. Keep the best identifier match in the final results.
        best_id = next((h for h in fused if h.id_match), None)
        if best_id is not None and all(not h.id_match for h in final):
            final = [*final[: top_k - 1], best_id]
    else:
        final = fused[:top_k]
    t2 = time.perf_counter()
    timings = {"search": round((t1 - t0) * 1000, 1), "rerank": round((t2 - t1) * 1000, 1)}
    # Log before/after so the reranker's effect is visible (see evals/run_evals.py for the measured gain).
    log.info("hybrid_search q=%r fused_top=%s reranked_top=%s", query,
             [(h.chunk_id, round(h.rrf_score, 4)) for h in fused[:top_k]],
             [(h.chunk_id, h.rerank_score and round(h.rerank_score, 3)) for h in final])
    return SearchResult(query=query, hits=final, candidates=fused, timings_ms=timings,
                        reranked=bool(use_reranker and fused))

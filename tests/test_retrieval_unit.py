from app.retrieval import Hit, keyword_terms, reciprocal_rank_fusion, rerank_text
from ingest.chunking import build_chunks, chunk_id_for, render_chunk, window_of
from ingest.parse import parse_line


def _hit(cid, vr=None, kr=None):
    return Hit(chunk_id=cid, log_set="x", text="", event_ids=[], vector_rank=vr, keyword_rank=kr)


def test_rrf_rewards_agreement():
    vec = [_hit("a", vr=1), _hit("b", vr=2), _hit("c", vr=3)]
    kw = [_hit("c", kr=1), _hit("d", kr=2)]
    fused = reciprocal_rank_fusion(vec, kw, k=60)
    ids = [h.chunk_id for h in fused]
    assert ids[0] == "c"  # found by both searches
    assert set(ids) == {"a", "b", "c", "d"}
    c = fused[0]
    assert abs(c.rrf_score - (1 / 63 + 1 / 61)) < 1e-9
    assert c.vector_rank == 3 and c.keyword_rank == 1


def test_rrf_limit():
    vec = [_hit(str(i), vr=i) for i in range(1, 30)]
    assert len(reciprocal_rank_fusion(vec, [], limit=20)) == 20


def test_keyword_terms_keep_codes_and_drop_stopwords():
    terms = keyword_terms("Why did the java.io.IOException happen on blk_-123 at 10.0.0.1?")
    assert "java.io.IOException" in terms and "blk_-123" in terms and "10.0.0.1" in terms
    assert "Why" not in terms and "the" not in terms


def test_windows_are_deterministic():
    lines = [f"081109 2036{i % 60:02d} 1 INFO comp: message {i}" for i in range(45)]
    events = [parse_line(ln, "hdfs", i + 1, "hdfs") for i, ln in enumerate(lines)]
    chunks = build_chunks(events, size=20)
    assert [c.chunk_id for c in chunks] == ["hdfs:w0", "hdfs:w1", "hdfs:w2"]
    assert chunks[0].event_ids[0] == "hdfs-1" and chunks[0].event_ids[-1] == "hdfs-20"
    assert len(chunks[2].event_ids) == 5
    assert window_of(21, 20) == 1 and chunk_id_for("hdfs", 1) == "hdfs:w1"
    # the same events in a different order produce the same chunks (streaming embedder relies on this)
    again = build_chunks(list(reversed(events)), size=20)
    assert [c.node_id for c in again] == [c.node_id for c in chunks]


def test_render_chunk_prefixes_ids():
    assert render_chunk("a\nb", ["x-1", "x-2"]) == "[x-1] a\n[x-2] b"


def test_rerank_text_dedupes_templates():
    text = "\n".join(["t INFO c: Received block blk_1 of size 5"] * 10 + ["t WARN c: Got exception"])
    assert rerank_text(text).count("\n") == 1


def test_identifier_terms_pick_rare_tokens():
    from app.retrieval import identifier_terms, keyword_terms

    terms = keyword_terms("Why did the DataNode fail to serve block blk_-29181 from 10.0.0.1 via java.io.IOException?")
    assert identifier_terms(terms) == ["blk_-29181", "10.0.0.1", "java.io.IOException"]
    assert identifier_terms(["block", "DataNode", "fail"]) == []


def test_identifier_match_beats_windows_found_by_both_legs():
    vec = [_hit("both", vr=1), _hit("x", vr=2)]
    exact = _hit("exact", kr=1)
    exact.id_match = True
    fused = reciprocal_rank_fusion(vec, [exact, _hit("both", kr=2)], k=60)
    assert fused[0].chunk_id == "exact"

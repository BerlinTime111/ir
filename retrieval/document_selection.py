"""Label-free document consensus for candidate and reader allocation."""
from __future__ import annotations


def document_consensus(rankings, chunk_lookup, k=60):
    """Each stream votes once per document, using its first original chunk rank.

    Repeated chunks cannot accumulate extra votes. Original ranks are retained
    so a deep hit does not become a top hit after document deduplication.
    """
    scores = {}
    for stream in rankings:
        seen = set()
        for rank, hit in enumerate(stream, 1):
            doc = chunk_lookup(hit["chunk_id"])["doc_id"]
            if doc not in seen:
                scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
                seen.add(doc)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def consensus_candidates(fused, rankings, chunk_lookup, limit, k=60):
    """First give distinct documents one best chunk; spare slots keep chunk RRF."""
    best = {}
    for hit in fused:
        best.setdefault(chunk_lookup(hit["chunk_id"])["doc_id"], hit)
    chosen = [best[doc] for doc, _ in document_consensus(rankings, chunk_lookup, k)][:limit]
    ids = {hit["chunk_id"] for hit in chosen}
    return chosen + [hit for hit in fused if hit["chunk_id"] not in ids]


def consensus_reader(ranked, consensus, limit=20, seed=10):
    """Keep top reranker documents, fill from consensus, preserve best passages."""
    best = {}
    for hit in ranked:
        best.setdefault(hit["doc_id"], hit)
    docs = list(best)[:min(seed, limit)]
    for doc, _ in consensus:
        if doc in best and doc not in docs and len(docs) < limit:
            docs.append(doc)
    for doc in best:
        if doc not in docs and len(docs) < limit:
            docs.append(doc)
    return [best[doc] for doc in docs]

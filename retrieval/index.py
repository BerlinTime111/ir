from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time

import numpy as np

from ir2026 import Corpus
from retrieval.api import APIClient
from retrieval.budget import EmbeddingBudget
from retrieval.pacing import TokenPacer
from retrieval.settings import ROOT, fingerprint, local_path

STOPWORDS = set("""a an the and or but if then than that this those these to of in on at by for from
with without as is are was were be been being it its their them they he she his her who whom whose
which what when where why how i me my we our you your does do did has have had can could would
should may might must will shall also about into over under between through during before after
some any all each both other such same very more most less only not no so up out born person
looking find full name question details particular following sometime individual according
passed away fits accurate facts mentioned century years year""".split())


def chunk_spans(text, size, overlap):
    """Character offsets preserve exact source spans; never drop a document tail."""
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            lower = start + size * 2 // 3
            boundary = text.rfind("\n\n", lower, end)
            if boundary < lower:
                boundary = text.rfind(" ", lower, end)
            if boundary >= lower:
                end = boundary + (2 if text[boundary:boundary + 2] == "\n\n" else 1)
        if text[start:end].strip():
            yield start, end
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def index_spec(cfg):
    return {"format_version": 1,
            "corpus_metadata_sha256": hashlib.sha256((ROOT / "corpus/documents.jsonl").read_bytes()).hexdigest(),
            "embedding_url": cfg["embedding_url"], "embedding_model": cfg["embedding_model"],
            "dimensions": cfg["dimensions"], "chunk_chars": cfg["chunk_chars"],
            "overlap_chars": cfg["overlap_chars"], "title_chars": cfg["title_chars"],
            "embedding_input_type": "document", "normalization": "l2",
            "bm25": "SQLite FTS5, porter unicode61, k1=1.2, b=0.75, title weight=2"}


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def create_lexical_index(cfg):
    directory = local_path(cfg["index_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    spec = index_spec(cfg)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["spec"] != spec:
            fields = ("format_version", "corpus_metadata_sha256", "chunk_chars", "overlap_chars", "title_chars", "bm25", "dimensions")
            same_lexical = all(manifest["spec"].get(field) == spec.get(field) for field in fields)
            # An API transport correction is safe only before any embeddings have been committed.
            empty_vectors = not np.load(directory / "completed.npy", mmap_mode="r").any()
            if same_lexical and empty_vectors:
                manifest["previous_empty_embedding_spec"] = manifest["spec"]
                manifest.update(spec=spec, fingerprint=fingerprint(spec))
                save_json(manifest_path, manifest)
            else:
                raise ValueError("Index configuration changed; use a different index_dir to rebuild")
        return manifest
    # A terminated initial build is recreated; completed embedding work is never overwritten.
    database = directory / "chunks.sqlite"
    database.unlink(missing_ok=True)
    reused = None
    source = local_path(cfg.get("lexical_source_dir", cfg["index_dir"]))
    if source != directory and (source / "manifest.json").exists():
        old = json.loads((source / "manifest.json").read_text())
        fields = ("format_version", "corpus_metadata_sha256", "chunk_chars", "overlap_chars", "title_chars", "bm25")
        if all(old["spec"].get(field) == spec.get(field) for field in fields):
            import shutil
            shutil.copy2(source / "chunks.sqlite", database)
            reused = old
    conn = sqlite3.connect(database)
    if reused:
        count = reused["chunks"]
        documents = reused["documents"]
        lexical_seconds = 0.0
        print(f"复用 BM25 索引：{documents} 文档，{count} 片段", flush=True)
    else:
        count, documents, lexical_seconds = populate_lexical_index(conn, cfg)
    conn.close()
    vectors = np.lib.format.open_memmap(directory / "vectors.npy", mode="w+", dtype=np.float32,
                                        shape=(count, cfg["dimensions"]))
    vectors.flush()
    completed = np.lib.format.open_memmap(directory / "completed.npy", mode="w+", dtype=np.bool_, shape=(count,))
    completed[:] = False
    completed.flush()
    manifest = {"spec": spec, "fingerprint": fingerprint(spec), "documents": documents,
                "chunks": count, "lexical_seconds": lexical_seconds,
                "lexical_reused_from": str(source) if reused else None,
                "embedding_complete": False, "embedding_completed_chunks": 0,
                "embedding_active_seconds": 0.0}
    save_json(manifest_path, manifest)
    return manifest


def populate_lexical_index(conn, cfg):
    conn.executescript("""
        PRAGMA journal_mode=DELETE;
        CREATE TABLE chunks(chunk_id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL,
                            start INTEGER NOT NULL, end INTEGER NOT NULL,
                            title TEXT NOT NULL, text TEXT NOT NULL);
        CREATE INDEX doc_chunks ON chunks(doc_id);
        CREATE VIRTUAL TABLE fts USING fts5(title,text,content='chunks',content_rowid='chunk_id',
                                           tokenize='porter unicode61');
    """)
    corpus = Corpus(ROOT / "corpus")
    count = 0
    started = time.monotonic()
    for doc_no, doc_id in enumerate(sorted(corpus.docs), 1):
        text = corpus.text(doc_id)
        match = re.search(r"(?m)^title:\s*(.+)$", text[:3000])
        title = (match.group(1) if match else "")[:cfg["title_chars"]]
        for start, end in chunk_spans(text, cfg["chunk_chars"], cfg["overlap_chars"]):
            count += 1
            values = (count, doc_id, start, end, title, text[start:end])
            conn.execute("INSERT INTO chunks VALUES(?,?,?,?,?,?)", values)
            conn.execute("INSERT INTO fts(rowid,title,text) VALUES(?,?,?)", (count, title, text[start:end]))
        if doc_no % 500 == 0:
            conn.commit()
            print(f"切块与 BM25 索引：{doc_no}/{len(corpus.docs)} 文档，{count} 片段", flush=True)
    conn.commit()
    conn.execute("INSERT INTO fts(fts) VALUES('optimize')")
    conn.execute("CREATE VIRTUAL TABLE vocab USING fts5vocab(fts, 'row')")
    conn.commit()
    return count, len(corpus.docs), round(time.monotonic() - started, 3)


def build_index(cfg, lexical_only=False, max_batches=None):
    directory = local_path(cfg["index_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    # OS locks disappear on crash, unlike stale PID files. This project targets macOS/Linux.
    import fcntl
    with (directory / "build.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another process is building this index") from exc
        manifest = create_lexical_index(cfg)
        if lexical_only or manifest["embedding_complete"]:
            return manifest
        conn = sqlite3.connect(directory / "chunks.sqlite")
        vectors = np.load(directory / "vectors.npy", mmap_mode="r+")
        completed = np.load(directory / "completed.npy", mmap_mode="r+")
        pending = np.flatnonzero(~completed)
        size = cfg["embedding_batch_size"]
        batches = [pending[i:i + size] for i in range(0, len(pending), size)]
        if max_batches is not None:
            batches = batches[:max_batches]
        print(f"向量编码：已有 {int(completed.sum())}/{len(completed)}，本次 {len(batches)} 批", flush=True)
        started = time.monotonic()
        budget = EmbeddingBudget(directory / "embedding_budget.jsonl", cfg["embedding_budget_cny"],
                                 cfg["prices_cny_per_million_tokens"]["embedding_input"])
        pacer = TokenPacer(cfg["embedding_tokens_per_minute"])

        def encode(ids, texts):
            client = APIClient(cfg, budget=budget, pacer=pacer)
            try:
                result = client.embed(texts)
                return ids, result, client.events, None
            except Exception as exc:
                return ids, None, client.events, str(exc)

        def submit(executor, ids):
            texts = []
            for idx in ids:
                title, text = conn.execute("SELECT title,text FROM chunks WHERE chunk_id=?", (int(idx) + 1,)).fetchone()
                texts.append((title + "\n" if title else "") + text)
            return executor.submit(encode, ids, texts)

        iterator = iter(batches)
        error = None
        done_count = 0
        with (directory / "embedding_api_usage.jsonl").open("a", encoding="utf-8") as audit:
            with ThreadPoolExecutor(max_workers=cfg["embedding_workers"]) as executor:
                futures = {submit(executor, ids) for ids in [next(iterator, None) for _ in range(cfg["embedding_workers"])] if ids is not None}
                while futures:
                    ready, futures = wait(futures, return_when=FIRST_COMPLETED)
                    for future in ready:
                        ids, result, events, failure = future.result()
                        for event in events:
                            audit.write(json.dumps(event, ensure_ascii=False) + "\n")
                        audit.flush()
                        if failure:
                            error = failure
                        else:
                            vectors[ids] = result
                            vectors.flush()
                            completed[ids] = True
                            completed.flush()
                        done_count += 1
                        if done_count % 20 == 0 or done_count == len(batches):
                            print(f"向量编码：{int(completed.sum())}/{len(completed)}，本次 {done_count}/{len(batches)} 批", flush=True)
                            manifest["embedding_completed_chunks"] = int(completed.sum())
                            save_json(directory / "manifest.json", manifest)
                        if not error:
                            following = next(iterator, None)
                            if following is not None:
                                futures.add(submit(executor, following))
            # If one call fails, drain already submitted calls and preserve their usage/vectors.
        manifest["embedding_completed_chunks"] = int(completed.sum())
        manifest["embedding_complete"] = bool(completed.all())
        manifest["embedding_active_seconds"] += round(time.monotonic() - started, 3)
        usage_client = APIClient(cfg)
        with (directory / "embedding_api_usage.jsonl").open() as stream:
            usage_client.events = [json.loads(line) for line in stream if line.strip()]
        manifest["embedding_usage"] = usage_client.usage()
        manifest["embedding_budget"] = budget.summary()
        manifest["disk_bytes"] = sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
        save_json(directory / "manifest.json", manifest)
        conn.close()
        if error:
            raise RuntimeError(error + "; completed batches saved; rerun prepare to resume")
        return manifest


class HybridIndex:
    def __init__(self, cfg, dense=True):
        self.cfg = cfg
        self.directory = local_path(cfg["index_dir"])
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["spec"] != index_spec(cfg):
            raise ValueError("Index configuration mismatch")
        self.conn = sqlite3.connect(f"file:{self.directory / 'chunks.sqlite'}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        self.hierarchy = None
        self.vectors = None
        if dense:
            if not self.manifest["embedding_complete"]:
                raise ValueError("Embedding index is incomplete; run prepare first")
            self.vectors = np.load(self.directory / "vectors.npy", mmap_mode="r")

    def chunk(self, chunk_id):
        row = self.conn.execute("SELECT * FROM chunks WHERE chunk_id=?", (int(chunk_id),)).fetchone()
        if row is None:
            if self.cfg.get("hierarchy_dir"):
                return self.hierarchy_index().node(int(chunk_id))
            raise ValueError("Unknown chunk ID")
        return dict(row)

    def hierarchy_index(self):
        if self.hierarchy is None:
            from retrieval.hierarchy import Hierarchy
            self.hierarchy = Hierarchy(self.cfg, self)
        return self.hierarchy

    def bm25(self, query):
        terms = list(dict.fromkeys(t.lower() for t in re.findall(r"[^\W_]+", query)
                                   if t.lower() not in STOPWORDS and len(t) >= 2))[:96]
        if not terms:
            return []
        expression = " OR ".join('"' + term + '"' for term in terms)
        rows = self.conn.execute("SELECT rowid,bm25(fts,2.0,1.0) AS score FROM fts WHERE fts MATCH ? "
                                 "ORDER BY score,rowid LIMIT ?", (expression, self.cfg["bm25_top_k"])).fetchall()
        return [{"chunk_id": row["rowid"], "score": -float(row["score"])} for row in rows]

    def dense(self, vector):
        scores = self.vectors @ np.asarray(vector, dtype=np.float32)
        k = min(self.cfg["dense_top_k"], len(scores))
        selected = np.argpartition(scores, len(scores) - k)[-k:]
        selected = sorted(selected, key=lambda i: (-float(scores[i]), int(i)))
        return [{"chunk_id": int(i) + 1, "score": float(scores[i])} for i in selected]

    def close(self):
        if self.hierarchy is not None:
            self.hierarchy.close()
        self.conn.close()


def fuse(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            cid = hit["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (k + rank)
    return [{"chunk_id": cid, "score": score}
            for cid, score in sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]

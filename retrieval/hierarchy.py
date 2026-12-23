"""Persistent L1 documents / L2 contiguous passage groups / existing L3 chunks.

No new embeddings, summaries, labels or web access. Every node is an exact
continuous source span; overlapping leaf text is counted once for coverage.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3

from ir2026 import Corpus
from retrieval.index import save_json
from retrieval.settings import ROOT, fingerprint, local_path


def union_length(spans):
    total, right = 0, -1
    for start, end in sorted(spans):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def section_groups(text, leaves, max_chars=6000):
    """Detect source headings; pack long/unmarked sections without new text.

    Leaf centres determine ownership. Bounds include the original leaves, so
    boundary-spanning leaves remain valid exact spans rather than being cut.
    This is structural heading detection, not learned semantic segmentation.
    """
    known = {"abstract", "introduction", "background", "methods", "results", "discussion",
             "conclusion", "conclusions", "references", "external links", "history", "career",
             "early life", "early life and education", "personal life", "death", "legacy",
             "education", "biography", "discography", "filmography", "awards", "occurrence",
             "properties", "structure", "structure and optical properties", "publications"}
    minor = {"a", "an", "the", "of", "and", "in", "on", "at", "for", "to", "with", "or"}
    boundaries = [0]
    for match in re.finditer(r"(?m)^([^\n]{1,100})$", text):
        line = match.group(1).strip()
        clean = re.sub(r"^[#*\s]+|[*\s]+$", "", line)
        words = clean.split()
        standalone = (match.start() == 0 or text[max(0, match.start() - 2):match.start()] == "\n\n") and text[match.end():match.end() + 2] == "\n\n"
        title_case = (1 <= len(words) <= 10 and any(c.isalpha() for c in clean) and
                      all(w.casefold() in minor or w[0].isupper() for w in words))
        numbered = bool(re.match(r"^(?:\d{1,2}[.)]\s+|\d{4}[^\w]+\d{4}:)", clean))
        accepted = (clean.casefold() in known or line.startswith("#") or numbered or
                    (standalone and title_case))
        if (accepted and not re.search(r"[|=:;.!?]$|https?://|^---$", clean) and
                (":" not in clean or numbered) and (match.start() - boundaries[-1] >= 400 or clean.casefold() in known)):
            boundaries.append(match.start())
    boundaries = sorted(set(boundaries))
    groups, group, section, boundary_index = [], [], -1, 0
    for leaf in leaves:
        centre = (leaf["start"] + leaf["end"]) // 2
        while boundary_index + 1 < len(boundaries) and boundaries[boundary_index + 1] <= centre:
            boundary_index += 1
        if group and (boundary_index != section or leaf["end"] - group[0]["start"] > max_chars):
            groups.append(group)
            group = []
        section = boundary_index
        group.append(leaf)
    if group:
        groups.append(group)
    return groups


class Hierarchy:
    def __init__(self, cfg, index):
        self.cfg, self.index = cfg, index
        self.directory = local_path(cfg["hierarchy_dir"])
        self.spec = {"format_version": 1, "index_fingerprint": index.manifest["fingerprint"],
                     "l2_children": cfg.get("hierarchy_l2_children", 3),
                     "l2_definition": "consecutive original leaves grouped by source order"}
        if cfg.get("hierarchy_layout", "groups") == "sections":
            self.spec.update(format_version=2, l2_definition="source headings with bounded consecutive leaf packing",
                             section_parser_version=1, section_max_chars=cfg.get("hierarchy_section_max_chars", 6000))
        self.corpus = Corpus(ROOT / "corpus")
        self._ensure()
        self.conn = sqlite3.connect(f"file:{self.directory / 'hierarchy.sqlite'}?mode=ro", uri=True)
        self.conn.row_factory = sqlite3.Row
        self.manifest = json.loads((self.directory / "manifest.json").read_text())

    def _ensure(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / "manifest.json"
        database = self.directory / "hierarchy.sqlite"
        if path.exists():
            if json.loads(path.read_text())["spec"] != self.spec or not database.exists():
                raise ValueError("Hierarchy differs from the index/config; use a new hierarchy_dir")
            return
        temporary = self.directory / "hierarchy.sqlite.building"
        temporary.unlink(missing_ok=True)
        conn = sqlite3.connect(temporary)
        try:
            conn.executescript("""
                CREATE TABLE nodes(node_id INTEGER PRIMARY KEY, doc_id TEXT NOT NULL,
                  level INTEGER NOT NULL, parent_id INTEGER, start INTEGER NOT NULL,
                  end INTEGER NOT NULL, anchor_chunk_id INTEGER NOT NULL);
                CREATE TABLE leaves(chunk_id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL,
                  doc_id TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL);
                CREATE INDEX leaves_parent ON leaves(parent_id);
                CREATE INDEX nodes_parent ON nodes(parent_id);
            """)
            rows = self.index.conn.execute(
                "SELECT chunk_id,doc_id,start,end FROM chunks ORDER BY doc_id,start,chunk_id")
            next_id = self.index.conn.execute("SELECT MAX(chunk_id) FROM chunks").fetchone()[0] + 1
            counts = {"l1": 0, "l2": 0, "l3": 0}
            current, children = None, []

            def store(doc_id, leaves):
                nonlocal next_id
                if not leaves:
                    return
                root = next_id
                next_id += 1
                conn.execute("INSERT INTO nodes VALUES(?,?,?,?,?,?,?)",
                             (root, doc_id, 1, None, 0, max(r["end"] for r in leaves), leaves[0]["chunk_id"]))
                counts["l1"] += 1
                group_size = self.spec["l2_children"]
                groups = (section_groups(self.corpus.text(doc_id), leaves, self.spec["section_max_chars"])
                          if self.spec["format_version"] == 2 else
                          [leaves[offset:offset + group_size] for offset in range(0, len(leaves), group_size)])
                for group in groups:
                    parent = next_id
                    next_id += 1
                    conn.execute("INSERT INTO nodes VALUES(?,?,?,?,?,?,?)",
                                 (parent, doc_id, 2, root, group[0]["start"], max(r["end"] for r in group),
                                  group[0]["chunk_id"]))
                    conn.executemany("INSERT INTO leaves VALUES(?,?,?,?,?)",
                                     [(r["chunk_id"], parent, doc_id, r["start"], r["end"]) for r in group])
                    counts["l2"] += 1
                    counts["l3"] += len(group)

            for row in rows:
                if current is not None and row["doc_id"] != current:
                    store(current, children)
                    children = []
                current = row["doc_id"]
                children.append(dict(row))
            store(current, children)
            conn.commit()
        finally:
            conn.close()
        os.replace(temporary, database)
        save_json(path, {"spec": self.spec, "fingerprint": fingerprint(self.spec), "nodes": counts,
                         "embedding_api_requests": 0})

    @lru_cache(maxsize=4096)
    def leaf(self, cid):
        row = self.conn.execute("SELECT * FROM leaves WHERE chunk_id=?", (cid,)).fetchone()
        if row is None:
            raise ValueError("Hierarchy input must contain original L3 leaf IDs")
        return dict(row)

    @lru_cache(maxsize=4096)
    def metadata(self, node_id):
        row = self.conn.execute("SELECT * FROM nodes WHERE node_id=?", (node_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown hierarchy parent ID")
        return dict(row)

    @lru_cache(maxsize=2048)
    def children(self, parent_id):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM leaves WHERE parent_id=? ORDER BY start,chunk_id", (parent_id,))]

    @lru_cache(maxsize=32)
    def text(self, doc_id):
        return self.corpus.text(doc_id)

    def node(self, node_id):
        meta = self.metadata(node_id)
        text = self.text(meta["doc_id"])
        if not 0 <= meta["start"] < meta["end"] <= len(text):
            raise ValueError("Hierarchy source offsets do not match the corpus")
        anchor = self.index.chunk(meta["anchor_chunk_id"])
        return {"chunk_id": node_id, "doc_id": meta["doc_id"], "start": meta["start"],
                "end": meta["end"], "text": text[meta["start"]:meta["end"]],
                "title": anchor["title"], "node_level": meta["level"], "parent_id": meta["parent_id"]}

    def transform(self, fused, rankings=None):
        strategy = self.cfg.get("context_strategy", "leaf")
        if strategy == "leaf":
            return fused, []
        limit = self.cfg.get("hierarchy_max_chars", 7200)
        supported = defaultdict(set)
        confidence_hits = (list({h["chunk_id"]: h for stream in rankings
                                for h in stream[:self.cfg.get("hierarchy_branch_top_k", 30)]}.values())
                           if rankings is not None and self.cfg.get("hierarchy_support_strategy") == "branch"
                           else fused[:self.cfg.get("hierarchy_hit_top_k", 100)])
        for hit in confidence_hits:
            leaf = self.leaf(hit["chunk_id"])
            supported[leaf["parent_id"]].add(hit["chunk_id"])
        promoted, decisions = set(), []
        # Fixed expansion always uses L2; auto requires distinct adjacent hits
        # and overlap-deduplicated source coverage before promoting to L2.
        parents = {self.leaf(h["chunk_id"])["parent_id"] for h in fused}
        for parent_id in sorted(parents):
            meta = self.metadata(parent_id)
            children = self.children(parent_id)
            hits = supported[parent_id]
            positions = {i for i, child in enumerate(children) if child["chunk_id"] in hits}
            adjacent = any(i + 1 in positions for i in positions)
            coverage = union_length([(c["start"], c["end"]) for c in children
                                     if c["chunk_id"] in hits]) / (meta["end"] - meta["start"])
            qualifies = (strategy == "fixed" or
                         (len(hits) >= self.cfg.get("hierarchy_min_hits", 2) and adjacent and
                          coverage >= self.cfg.get("hierarchy_coverage_threshold", .6)))
            if qualifies and meta["end"] - meta["start"] <= limit:
                promoted.add(parent_id)
                decisions.append({"node_id": parent_id, "doc_id": meta["doc_id"], "level": 2,
                                  "hit_leaf_ids": sorted(hits), "total_children": len(children),
                                  "coverage": round(coverage, 6), "reason": strategy})
        roots = defaultdict(list)
        if strategy in ("auto", "dual"):
            for parent in promoted:
                roots[self.metadata(parent)["parent_id"]].append(parent)
        root_promotions = set()
        for root_id, hit_parents in sorted(roots.items()):
            meta = self.metadata(root_id)
            coverage = union_length([(self.metadata(p)["start"], self.metadata(p)["end"])
                                     for p in hit_parents]) / (meta["end"] - meta["start"])
            if (len(hit_parents) >= 2 and meta["end"] - meta["start"] <= limit and
                    coverage >= self.cfg.get("hierarchy_root_threshold", .6)):
                root_promotions.add(root_id)
                decisions.append({"node_id": root_id, "doc_id": meta["doc_id"], "level": 1,
                                  "hit_parent_ids": sorted(hit_parents), "coverage": round(coverage, 6),
                                  "reason": "auto"})
        scores, origins = {}, defaultdict(list)
        for hit in fused:
            parent = self.leaf(hit["chunk_id"])["parent_id"]
            root = self.metadata(parent)["parent_id"]
            node_id = root if root in root_promotions else parent if parent in promoted else hit["chunk_id"]
            scores[node_id] = max(scores.get(node_id, 0), hit["score"])
            origins[node_id].append(hit["chunk_id"])
        out = [{"chunk_id": cid, "score": score} for cid, score in
               sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))]
        for d in decisions:
            d["replacement_leaf_ids"] = origins.get(d["node_id"], [])
            d["exported"] = d["node_id"] in scores
        return out, decisions

    def augment(self, selected, rankings):
        """Keep every selected leaf; add one bounded contextual view per doc.

        A contextual view may be a qualifying merged node or an isolated leaf's
        source section. The latter is logged separately from upward promotion.
        """
        from retrieval.index import fuse
        _, decisions = self.transform(fuse(rankings, self.cfg["rrf_k"]), rankings)
        eligible = {d["node_id"] for d in decisions if d["exported"]}
        roots = {d["doc_id"]: d["node_id"] for d in decisions if d["level"] == 1 and d["exported"]}
        contexts = {}
        for hit in selected:
            parent = self.leaf(hit["chunk_id"])["parent_id"]
            node_id = roots.get(hit["doc_id"], parent)
            meta = self.metadata(node_id)
            if meta["end"] - meta["start"] > self.cfg.get("hierarchy_max_chars", 7200):
                continue
            priority = (int(node_id in eligible), hit["score"])
            if hit["doc_id"] not in contexts or priority > contexts[hit["doc_id"]][0]:
                contexts[hit["doc_id"]] = (priority, node_id, hit)
        chosen = sorted(contexts.values(), key=lambda item: (-item[0][0], -item[0][1], item[1]))
        added = []
        for _, node_id, hit in chosen[:self.cfg.get("hierarchy_parent_candidates", 100)]:
            node = self.node(node_id)
            # Do not pay twice for identical single-leaf representations.
            if node["start"] == hit["start"] and node["end"] == hit["end"]:
                continue
            added.append({**node, "score": hit["score"]})
        return selected + added, decisions, [h["chunk_id"] for h in added]

    def close(self):
        self.conn.close()
        self.leaf.cache_clear()
        self.metadata.cache_clear()
        self.children.cache_clear()
        self.text.cache_clear()

import hashlib
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ir2026 import write_jsonl
from retrieval.hierarchy import Hierarchy, union_length, section_groups


class HierarchyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        docs = self.root / "corpus/docs"
        docs.mkdir(parents=True)
        self.text = "".join(f"{i:04d} " for i in range(140))
        (docs / "doc.txt").write_text(self.text)
        write_jsonl(self.root / "corpus/documents.jsonl", [{"doc_id": "doc", "path": "docs/doc.txt",
                      "sha256": hashlib.sha256(self.text.encode()).hexdigest()}])
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("CREATE TABLE chunks(chunk_id INTEGER PRIMARY KEY,doc_id TEXT,start INT,end INT)")
        for i in range(6):
            self.conn.execute("INSERT INTO chunks VALUES(?,?,?,?)", (i + 1, "doc", i * 100, i * 100 + 200))
        self.index = SimpleNamespace(conn=self.conn, manifest={"fingerprint": "test-index"},
                                     chunk=lambda cid: {"title": "Synthetic original"})
        self.cfg = {"hierarchy_dir": str(self.root / "hierarchy"), "hierarchy_l2_children": 3,
                    "context_strategy": "auto", "hierarchy_hit_top_k": 100,
                    "hierarchy_min_hits": 2, "hierarchy_coverage_threshold": .6,
                    "hierarchy_root_threshold": .6, "hierarchy_max_chars": 7200}
        with patch("retrieval.hierarchy.ROOT", self.root), \
                patch("retrieval.api.APIClient.embed", side_effect=AssertionError("Must not embed parents")):
            self.hierarchy = Hierarchy(self.cfg, self.index)

    def tearDown(self):
        self.hierarchy.close()
        self.conn.close()
        self.temp.cleanup()

    @staticmethod
    def hits(*ids):
        return [{"chunk_id": cid, "score": 1 / (60 + n)} for n, cid in enumerate(ids, 1)]

    def test_parent_mapping_is_complete_and_source_spans_are_exact(self):
        self.assertEqual(self.hierarchy.manifest["nodes"], {"l1": 1, "l2": 2, "l3": 6})
        self.assertEqual(self.hierarchy.manifest["embedding_api_requests"], 0)
        parent = self.hierarchy.leaf(2)["parent_id"]
        node = self.hierarchy.node(parent)
        self.assertEqual(node["text"], self.text[:400])
        self.assertEqual([r["chunk_id"] for r in self.hierarchy.children(parent)], [1, 2, 3])

    def test_one_hit_or_repeated_hit_does_not_trigger_auto_merging(self):
        for ids in [(1,), (1, 1)]:
            out, decisions = self.hierarchy.transform(self.hits(*ids))
            self.assertEqual([h["chunk_id"] for h in out], [1])
            self.assertEqual(decisions, [])

    def test_overlap_is_not_double_counted_for_coverage(self):
        self.cfg["hierarchy_coverage_threshold"] = .8
        out, decisions = self.hierarchy.transform(self.hits(1, 2))
        self.assertEqual([h["chunk_id"] for h in out], [1, 2])
        self.assertEqual(decisions, [])
        self.assertEqual(union_length([(0, 200), (100, 300)]), 300)

    def test_two_adjacent_hits_promote_parent_without_score_inflation(self):
        hits = self.hits(1, 2)
        out, decisions = self.hierarchy.transform(hits)
        self.assertEqual(len(out), 1)
        self.assertEqual(self.hierarchy.node(out[0]["chunk_id"])["node_level"], 2)
        self.assertEqual(out[0]["score"], max(h["score"] for h in hits))
        self.assertEqual(decisions[0]["coverage"], .75)

    def test_fixed_expansion_also_expands_an_isolated_hit(self):
        self.cfg["context_strategy"] = "fixed"
        out, _ = self.hierarchy.transform(self.hits(1))
        self.assertEqual(self.hierarchy.node(out[0]["chunk_id"])["text"], self.text[:400])

    def test_root_rollup_is_continuous_and_respects_length_cap(self):
        out, decisions = self.hierarchy.transform(self.hits(1, 2, 3, 4, 5, 6))
        self.assertEqual(len(out), 1)
        root = self.hierarchy.node(out[0]["chunk_id"])
        self.assertEqual(root["node_level"], 1)
        self.assertEqual(root["text"], self.text)
        self.cfg["hierarchy_max_chars"] = 600
        out, _ = self.hierarchy.transform(self.hits(1, 2, 3, 4, 5, 6))
        self.assertEqual(len(out), 2)
        self.assertTrue(all(self.hierarchy.node(h["chunk_id"])["node_level"] == 2 for h in out))

    def test_branch_support_can_promote_neighbours_beyond_global_cutoff(self):
        self.cfg.update(hierarchy_hit_top_k=1, hierarchy_branch_top_k=1)
        out, _ = self.hierarchy.transform(self.hits(1, 2), [self.hits(1), self.hits(2)])
        self.assertEqual(len(out), 2)
        self.cfg["hierarchy_support_strategy"] = "branch"
        out, _ = self.hierarchy.transform(self.hits(1, 2), [self.hits(1), self.hits(2)])
        self.assertEqual(len(out), 1)
        self.assertEqual(self.hierarchy.node(out[0]["chunk_id"])["node_level"], 2)

    def test_dual_context_preserves_the_original_leaf_and_exact_parent_span(self):
        self.cfg.update(context_strategy="dual", rrf_k=60)
        leaf = {"chunk_id": 1, "doc_id": "doc", "start": 0, "end": 200,
                "text": self.text[:200], "score": .03, "title": "Synthetic original"}
        out, _, added = self.hierarchy.augment([leaf], [self.hits(1)])
        self.assertEqual(out[0], leaf)
        self.assertEqual(len(added), 1)
        self.assertEqual(out[1]["text"], self.text[:400])

    def test_detected_headings_keep_adjacent_sections_in_separate_groups(self):
        text = "Introduction\n\n" + "intro content " * 40 + "\n\nDeath\n\n" + "death content " * 40
        split = text.index("Death")
        leaves = [{"chunk_id": 1, "start": 20, "end": 220},
                  {"chunk_id": 2, "start": 220, "end": 420},
                  {"chunk_id": 3, "start": split + 10, "end": split + 210}]
        groups = section_groups(text, leaves)
        self.assertEqual([[h["chunk_id"] for h in group] for group in groups], [[1, 2], [3]])

    def test_unmarked_long_sections_remain_bounded_and_all_leaves_are_assigned(self):
        leaves = [{"chunk_id": i + 1, "start": i * 100, "end": i * 100 + 200} for i in range(6)]
        groups = section_groups(self.text, leaves, max_chars=350)
        self.assertEqual([h["chunk_id"] for group in groups for h in group], list(range(1, 7)))
        self.assertTrue(all(group[-1]["end"] - group[0]["start"] <= 350 for group in groups))


if __name__ == "__main__":
    unittest.main()

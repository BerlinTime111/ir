import json
import time
from types import SimpleNamespace
import unittest

from ir2026 import POLICY
from retrieval.branch_reader import BranchReader, interleave_documents, read_intervals
from retrieval.pipeline import QuerySession
from retrieval.settings import load_settings


class BranchReaderTests(unittest.TestCase):
    def test_branch_preserves_global_seed_and_rescues_indirect_document(self):
        rows = [{"doc_id": str(i), "chunk_id": i, "score": 1 / i} for i in range(1, 31)]
        branches = [[rows[24], rows[0], rows[1]], [rows[25], rows[0], rows[2]]]
        ranked = interleave_documents(rows, branches, seed=4)
        self.assertEqual([h["doc_id"] for h in ranked[:4]], ["1", "2", "3", "4"])
        self.assertEqual([h["doc_id"] for h in ranked[4:7]], ["25", "26", "5"])
        self.assertEqual(len({h["doc_id"] for h in ranked}), 30)
        self.assertEqual(interleave_documents(rows, [], 4), rows)

    def test_navigation_reads_original_contents_away_from_winning_chunk(self):
        text = "Preface\n" + "a" * 4000 + "\nTABLE OF CONTENTS\n1. Introduction\n2. Regional Songs\n3. Conclusions\n" + "b" * 7000
        hit = {"start": 9000, "end": 10000}
        spans = read_intervals(text, hit, "What chapter precedes Conclusions in the thesis?", {})
        self.assertTrue(any("2. Regional Songs" in text[a:b] for a, b in spans))
        self.assertTrue(any(a <= 9000 and b >= 10000 for a, b in spans))
        ordinary = read_intervals(text, hit, "Who founded this business?", {})
        self.assertFalse(any("2. Regional Songs" in text[a:b] for a, b in ordinary))

    def make_session(self, invalid=False):
        text = "The Orion Institute is in Chile. It was founded in 1910. " * 5
        hits = [{"doc_id": str(i), "chunk_id": i, "title": "Original title", "text": text,
                 "start": 0, "end": len(text), "score": 1 / i} for i in range(1, 21)]
        logs = []
        tools = SimpleNamespace(started=time.monotonic(), limits=POLICY,
                                corpus=SimpleNamespace(text=lambda doc_id: text),
                                record_retrieval=lambda *args: logs.append(args))
        def chat(system, request, limit):
            data = json.loads(request)
            source = next(s for s in data["sources"] if s["doc_id"] == "12")
            eid = "invented" if invalid else source["units"][0]["evidence_id"]
            return {"fields": [{"name": "name", "value": "Orion Institute", "evidence_ids": [eid]},
                               {"name": "country", "value": "Chile", "evidence_ids": [eid]}],
                    "supporting_evidence_ids": []}
        client = SimpleNamespace(remaining=lambda: 600, chat=chat)
        session = QuerySession(load_settings(), None, {"question": "Name and country?"}, tools, "branch_reader", client)
        session.publish(hits)
        return session, hits, logs

    def test_numbered_evidence_promotes_a_supported_document_below_ten(self):
        session, hits, logs = self.make_session()
        BranchReader(session).answer(hits, hits)
        self.assertEqual(session.result["answer"], "Orion Institute; Chile")
        self.assertEqual(session.result["doc_ids"][0], "12")
        self.assertEqual(len(session.result["doc_ids"]), 10)
        self.assertEqual(len(session.result["evidence"]), 1)
        self.assertIn(session.result["evidence"][0]["text"], hits[0]["text"])

    def test_unknown_evidence_id_cannot_become_an_answer(self):
        session, hits, logs = self.make_session(invalid=True)
        BranchReader(session).answer(hits, hits)
        self.assertEqual(session.result["status"], "no_answer")
        self.assertEqual(session.result["answer"], "")

    def test_each_branch_reranks_the_identical_candidate_pool(self):
        session, hits, logs = self.make_session()
        calls = []
        def rerank(query, passages):
            calls.append((query, passages))
            return [{"index": i, "relevance_score": 1.0} for i in reversed(range(len(passages)))]
        session.client.rerank = rerank
        BranchReader(session).rerank_branches(hits, hits, ["clue A", "clue B"])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(len(calls[0][1]), 20)

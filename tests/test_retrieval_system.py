"""Integration checks with synthetic corpus and deterministic model substitutes."""
import hashlib
import io
from http.client import IncompleteRead
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ir2026 import Corpus, CorpusTools, POLICY, validate_results, write_jsonl
from retrieval.api import APIClient, APIError, QueryTimeout
from retrieval.index import HybridIndex, build_index, chunk_spans
from retrieval.pipeline import RetrievalPipeline, QuerySession
from retrieval.settings import load_settings
from retrieval.budget import EmbeddingBudget, EmbeddingBudgetExceeded


class SyntheticAPI:
    embeddings = 0
    fail_rerank = False
    bad_quote = False
    rewrite_requests = []

    def __init__(self, cfg, deadline=None, audit=None, budget=None, pacer=None):
        self.cfg, self.audit = cfg, audit
        self.events = []

    def remaining(self):
        return 600

    def event(self, kind):
        e = {"kind": kind, "model": "synthetic", "attempt": 1, "success": True,
             "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}, "elapsed_seconds": 0}
        self.events.append(e)
        if self.audit:
            self.audit(e)

    def embed(self, texts, query=False):
        type(self).embeddings += len(texts)
        self.event("embedding")
        vectors = np.array([[1.0, 0.0] if "Orion" in t else [0.0, 1.0] for t in texts], dtype=np.float32)
        return vectors

    def rerank(self, question, passages):
        if self.fail_rerank:
            raise QueryTimeout("Synthetic timeout")
        self.event("rerank")
        return sorted([{"index": i, "relevance_score": 1.0 if "Orion" in p else .2}
                       for i, p in enumerate(passages)], key=lambda r: -r["relevance_score"])

    def chat(self, system, user, max_tokens):
        self.event("chat")
        data = json.loads(user)
        if "required_queries" in data:
            type(self).rewrite_requests.append(data)
            return {"queries": ["Orion University astronomer", "Orion fellowship award"]}
        source = next(s for s in data["sources"] if "Orion" in s["text"])
        quote = "This quote is entirely invented by the test." if self.bad_quote else source["text"][:80]
        return {"answer": "Orion University", "citations": [{"chunk_id": source["chunk_id"], "quote": quote}]}

    def usage(self):
        return {"model_input_tokens": len(self.events) * 5, "model_output_tokens": len(self.events) * 2,
                "api_requests": len(self.events), "estimated_cost_cny": None, "token_notes": "Synthetic test usage."}


class RetrievalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        docs = self.root / "corpus/docs"
        docs.mkdir(parents=True)
        values = {"d1": "title: Orion University\nAn astronomer at Orion University won a fellowship in 2020. " * 6,
                  "d2": "title: Delta Institute\nA biologist at Delta Institute studied birds and habitats. " * 6}
        meta = []
        for doc_id, text in values.items():
            (docs / f"{doc_id}.txt").write_text(text)
            meta.append({"doc_id": doc_id, "path": f"docs/{doc_id}.txt", "sha256": hashlib.sha256(text.encode()).hexdigest()})
        write_jsonl(self.root / "corpus/documents.jsonl", meta)
        self.cfg = load_settings()
        self.cfg.update(index_dir=str(self.root / "index"), dimensions=2, chunk_chars=200,
                        overlap_chars=30, embedding_workers=1, rerank_candidates=6,
                        bm25_top_k=10, dense_top_k=10)
        SyntheticAPI.embeddings = 0
        SyntheticAPI.fail_rerank = False
        SyntheticAPI.bad_quote = False
        SyntheticAPI.rewrite_requests = []
        self.patches = [patch("retrieval.index.ROOT", self.root), patch("retrieval.index.APIClient", SyntheticAPI),
                        patch("retrieval.pipeline.APIClient", SyntheticAPI)]
        for p in self.patches:
            p.start()
        # Build the entire synthetic corpus with the same persistent code as production.
        build_index(self.cfg)
        self.index = HybridIndex(self.cfg)
        self.corpus = Corpus(self.root / "corpus")
        self.question = {"id": "q1", "question": "Which university employed the Orion astronomer?"}

    def tearDown(self):
        self.index.close()
        for p in reversed(self.patches):
            p.stop()
        self.temp.cleanup()

    def run_variant(self, variant):
        trace = self.root / variant / "q1.jsonl"
        trace.parent.mkdir()
        tools = CorpusTools(self.corpus, "q1", trace_path=trace, method_type="retrieval")
        result = RetrievalPipeline(self.cfg, self.index).solve(self.question, tools, variant)
        result["id"] = "q1"
        result["usage"].update(tool_calls=0, trace_events=len(tools.trace), elapsed_seconds=0, tool_calls_complete=True)
        self.assertEqual(validate_results([self.question], [result], self.corpus, POLICY, trace.parent, "retrieval"), [])
        return result, tools

    def test_all_variants_keep_exact_evidence_and_ablation_only_changes_feedback(self):
        for variant in ("bm25", "baseline", "query_only", "feedback"):
            with self.subTest(variant=variant):
                result, tools = self.run_variant(variant)
                self.assertEqual(result["doc_ids"][0], "d1")
                self.assertEqual(result["status"], "no_answer" if variant == "bm25" else "ok")
        without, with_evidence = SyntheticAPI.rewrite_requests
        self.assertEqual(without["evidence"], [])
        self.assertTrue(with_evidence["evidence"])
        self.assertEqual(without["required_queries"], with_evidence["required_queries"])

    def test_timeout_preserves_retrieved_documents_and_logs(self):
        SyntheticAPI.fail_rerank = True
        result, tools = self.run_variant("baseline")
        self.assertEqual(result["status"], "timeout")
        self.assertIn("d1", result["doc_ids"])
        self.assertTrue(result["evidence"])
        self.assertEqual(tools.trace[-1]["tool"], "pipeline_failure")

    def test_invented_citation_cannot_produce_an_ok_answer(self):
        SyntheticAPI.bad_quote = True
        result, tools = self.run_variant("baseline")
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(result["answer"], "")
        self.assertEqual(tools.trace[-1]["output"]["rejected_citations"], 1)

    def test_completed_index_resume_does_not_repeat_paid_encoding(self):
        before = SyntheticAPI.embeddings
        manifest = build_index(self.cfg)
        self.assertTrue(manifest["embedding_complete"])
        self.assertEqual(SyntheticAPI.embeddings, before)
        changed = {**self.cfg, "overlap_chars": 25}
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            build_index(changed)


class BoundaryAndAccountingTests(unittest.TestCase):
    def test_branch_pool_keeps_seed_candidates_and_adds_new_branch_documents(self):
        chunks = {i: {"chunk_id": i, "doc_id": str(i), "start": 0, "end": 60,
                       "text": "Exact original passage with adequate source length.", "title": ""}
                  for i in range(1, 6)}
        streams = [[{"chunk_id": cid, "score": 1.0} for cid in ids]
                   for ids in ([1, 2, 3], [4, 1, 2, 3], [5, 1, 2, 3])]
        tools = SimpleNamespace(started=time.monotonic(), limits=POLICY,
                                record_retrieval=lambda *args: None)
        cfg = {**load_settings(), "candidate_strategy": "anchored_branch", "branch_seed_candidates": 2,
               "rerank_candidates": 4}
        session = QuerySession(cfg, SimpleNamespace(chunk=lambda cid: chunks[cid]),
                               {"question": "clue"}, tools, "feedback", SyntheticAPI(cfg))
        selected = session.candidates(streams)
        self.assertEqual([h["chunk_id"] for h in selected[:2]], [1, 2])
        self.assertIn(4, [h["chunk_id"] for h in selected])
        self.assertEqual(len(selected), 4)

    def test_wider_reader_can_select_a_verified_document_below_rank_ten(self):
        text = "This original source sentence supports the requested answer."
        ranked = [{"chunk_id": i, "doc_id": str(i), "start": 0, "end": len(text),
                   "text": text, "title": "", "score": 1 / i} for i in range(1, 13)]
        cfg = {**load_settings(), "answer_documents": 12, "answer_select_documents": True,
               "answer_style": "compact"}
        tools = SimpleNamespace(started=time.monotonic(), limits=POLICY,
                                corpus=SimpleNamespace(text=lambda doc_id: text),
                                record_retrieval=lambda *args: None)
        client = SyntheticAPI(cfg)
        session = QuerySession(cfg, None, {"question": "Which entity?"}, tools, "feedback", client)
        session.publish(ranked)
        self.assertNotIn("12", session.result["doc_ids"])
        with patch.object(client, "chat", return_value={"answer": "Entity", "citations": [
                {"chunk_id": 12, "quote": text}]}) as chat:
            session.answer(ranked)
        self.assertEqual(len(json.loads(chat.call_args.args[1])["sources"]), 12)
        self.assertEqual(session.result["status"], "ok")
        self.assertEqual(session.result["doc_ids"][0], "12")
        self.assertEqual(len(session.result["doc_ids"]), 10)
        self.assertEqual(session.result["evidence"][0]["doc_id"], "12")

    def test_balanced_pool_preserves_a_distinct_recall_stream_candidate(self):
        chunks = {i: {"chunk_id": i, "doc_id": str(i), "start": 0, "end": 80,
                       "text": "Continuous original text with sufficient length. " * 2, "title": ""}
                  for i in range(1, 5)}
        streams = [[{"chunk_id": i, "score": 1.0} for i in ids]
                   for ids in ([1, 2, 3], [4, 1, 2, 3], [1, 2, 3])]
        tools = SimpleNamespace(started=time.monotonic(), limits=POLICY,
                                record_retrieval=lambda *args: None)
        index = SimpleNamespace(chunk=lambda cid: chunks[cid])
        cfg = {**load_settings(), "rerank_candidates": 3}
        ordinary = QuerySession(cfg, index, {"question": "clue"}, tools, "feedback", SyntheticAPI(cfg))
        self.assertNotIn("4", [h["doc_id"] for h in ordinary.candidates(streams)])
        cfg = {**cfg, "candidate_strategy": "balanced"}
        balanced = QuerySession(cfg, index, {"question": "clue"}, tools, "feedback", SyntheticAPI(cfg))
        selected = balanced.candidates(streams)
        self.assertIn("4", [h["doc_id"] for h in selected])
        self.assertEqual(len(selected), 3)
        self.assertEqual(len({h["doc_id"] for h in selected}), 3)

    def test_chat_truncation_is_explicit_and_audited_without_response_content(self):
        cfg = load_settings()
        response = {"choices": [{"finish_reason": "length", "message": {"content": '{"answer":'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1400}}
        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": "synthetic-test-key"}), \
                patch("retrieval.api.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
            client = APIClient(cfg)
            with self.assertRaisesRegex(APIError, "truncated"):
                client.chat("JSON only", "question", 1400)
        self.assertEqual(client.events[0]["finish_reason"], "length")
        self.assertEqual(client.usage()["api_requests"], 1)
        self.assertEqual(client.usage()["model_output_tokens"], 1400)
        self.assertNotIn("content", client.events[0])

    def test_replay_refuses_test_or_non_pool_changes_before_api_access(self):
        from retrieval.replay import replay_pools
        from retrieval.settings import public_settings
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            source.mkdir()
            cfg = load_settings()
            info = {"split": "test", "settings": public_settings(cfg)}
            (source / "run_info.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "train/dev"):
                replay_pools(cfg, source, Path(temp) / "output")
            info["split"] = "train"
            (source / "run_info.json").write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "only candidate"):
                replay_pools({**cfg, "chat_model": "different-model"}, source, Path(temp) / "output")

    def test_native_embedding_accepts_both_provider_index_formats(self):
        for field in ("index", "text_index"):
            cfg = {**load_settings(), "dimensions": 2}
            response = {"output": {"embeddings": [{field: 1, "embedding": [0, 1]},
                                                     {field: 0, "embedding": [1, 0]}]},
                        "usage": {"total_tokens": 10}}
            with patch.dict("os.environ", {"DASHSCOPE_API_KEY": "synthetic-test-key"}), \
                    patch("retrieval.api.urlopen", return_value=io.BytesIO(json.dumps(response).encode())):
                vectors = APIClient(cfg).embed(["first", "second"])
            np.testing.assert_array_equal(vectors, [[1, 0], [0, 1]])

    def test_connection_interruption_retries_and_keeps_unknown_usage(self):
        cfg = {**load_settings(), "dimensions": 2, "max_retries": 1}
        response = {"output": {"embeddings": [{"index": 0, "embedding": [1, 0]}]},
                    "usage": {"total_tokens": 10}}
        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": "synthetic-test-key"}), \
                patch("retrieval.api.urlopen", side_effect=[IncompleteRead(b"partial", 10),
                                                            io.BytesIO(json.dumps(response).encode())]), \
                patch("retrieval.api.time.sleep"):
            client = APIClient(cfg)
            client.embed(["source"])
        self.assertEqual(client.usage()["api_requests"], 2)
        self.assertIsNone(client.usage()["model_input_tokens"])
        self.assertNotIn("synthetic-test-key", json.dumps(client.events))

    def test_budget_survives_restart_and_counts_unknown_requests_conservatively(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ledger.jsonl"
            ledger = EmbeddingBudget(path, .001, .125)
            payload = {"model": "synthetic", "input": ["a" * 1000]}
            first = ledger.reserve("embedding", payload)
            ledger.settle(first, {"usage": {"total_tokens": 250}})
            second = ledger.reserve("embedding", payload)
            restart = EmbeddingBudget(path, .001, .125)
            self.assertAlmostEqual(restart.consumed(), (250 + 1256) * .125 / 1e6)
            for _ in range(5):
                restart.reserve("embedding", payload)
            with self.assertRaises(EmbeddingBudgetExceeded):
                restart.reserve("embedding", payload)

    def test_unicode_chunking_covers_tail_and_preserves_source_offsets(self):
        text = ("段落🙂 中文和 English words.\n\n" * 30) + "END_MARKER"
        spans = list(chunk_spans(text, 160, 25))
        covered = np.zeros(len(text), dtype=bool)
        for start, end in spans:
            covered[start:end] = True
            self.assertLessEqual(end - start, 160)
        self.assertTrue(covered.all())
        self.assertEqual(spans[-1][1], len(text))

    def test_failed_request_makes_usage_unknown_but_keeps_known_subtotals(self):
        client = APIClient(load_settings())
        client.events = [{"kind": "rerank", "success": True, "usage": {"total_tokens": 123}},
                         {"kind": "rerank", "success": False, "usage": None}]
        usage = client.usage()
        self.assertIsNone(usage["model_input_tokens"])
        self.assertIsNone(usage["model_output_tokens"])
        self.assertEqual(usage["api_usage"]["rerank"]["known_input_tokens"], 123)
        self.assertEqual(usage["api_requests"], 2)

    def test_deepseek_chat_uses_dedicated_key_and_payload_format(self):
        from retrieval.settings import public_settings
        cfg = load_settings("configs/baseline1_deepseek_flash.json")
        self.assertNotIn("chat_api_key_file", public_settings(cfg))
        seen = []

        def fake_urlopen(req, timeout=None):
            seen.append((req.full_url, req.get_header("Authorization"), json.loads(req.data.decode("utf-8"))))
            if "chat/completions" in req.full_url:
                body = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ready": true}'}}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 5}}
            else:
                body = {"output": {"results": [{"index": 0, "relevance_score": 0.9}]},
                        "usage": {"total_tokens": 8}}
            return io.BytesIO(json.dumps(body).encode("utf-8"))

        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": "dash-secret", "DEEPSEEK_API_KEY": "ds-secret"}), \
                patch("retrieval.api.urlopen", side_effect=fake_urlopen):
            client = APIClient(cfg)
            client.rerank("q", ["doc"])
            parsed = client.chat("Return JSON.", "{}", 64)
        self.assertEqual(parsed, {"ready": True})
        self.assertEqual(seen[0][1], "Bearer dash-secret")
        self.assertEqual(seen[1][1], "Bearer ds-secret")
        self.assertEqual(seen[1][2]["model"], "deepseek-flash")
        self.assertEqual(seen[1][2]["thinking"], {"type": "disabled"})
        self.assertNotIn("enable_thinking", seen[1][2])
        self.assertNotIn("seed", seen[1][2])


if __name__ == "__main__":
    unittest.main()

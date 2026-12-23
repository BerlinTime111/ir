"""Unit and integration tests for Baseline 2 (minimal ReAct retrieval agent)."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from ir2026 import Corpus, CorpusTools, POLICY, count_model_tool_calls, validate_results, write_jsonl
from retrieval.api import QueryTimeout
from retrieval.index import HybridIndex, build_index
from retrieval.pipeline import RetrievalPipeline
from retrieval.settings import load_settings


class ScriptedAgentAPI:
    def __init__(self, cfg, responses, deadline=None, audit=None, fail_on_rerank=False):
        self.cfg = cfg
        self.responses = list(responses)
        self.audit = audit
        self.fail_on_rerank = fail_on_rerank
        self.events = []
        self.calls = []

    def remaining(self):
        return 600

    def _emit(self, kind):
        event = {
            "kind": kind,
            "model": "synthetic",
            "attempt": 1,
            "success": True,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "elapsed_seconds": 0.01,
        }
        self.events.append(event)
        if self.audit:
            self.audit(event)

    def embed(self, texts, query=False):
        self._emit("embedding")
        return np.array([[1.0, 0.0] if "Orion" in t or "astron" in t.lower() else [0.0, 1.0] for t in texts], dtype=np.float32)

    def rerank(self, question, passages):
        if self.fail_on_rerank:
            raise QueryTimeout("Synthetic timeout during rerank")
        self._emit("rerank")
        return sorted(
            [{"index": i, "relevance_score": 0.9 if "Orion" in p else 0.1} for i, p in enumerate(passages)],
            key=lambda r: -r["relevance_score"],
        )

    def chat_messages(self, messages, max_tokens, tools=None, tool_choice=None, json_mode=False):
        self._emit("chat")
        self.calls.append({"messages": list(messages), "tools": tools, "json_mode": json_mode})
        return self.responses.pop(0)

    def usage(self):
        return {
            "api_requests": len(self.events),
            "model_input_tokens": len(self.events) * 10,
            "model_output_tokens": len(self.events) * 5,
            "estimated_cost_cny": None,
            "token_notes": "Synthetic agent test usage.",
        }


class BasicAgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        docs = self.root / "corpus/docs"
        docs.mkdir(parents=True)
        self.d1_quote = "An astronomer at Orion University won the Stellar Fellowship in 2020."
        values = {
            "d1": f"title: Orion University\n{self.d1_quote} " * 5,
            "d2": "title: Delta Institute\nA marine biologist at Delta Institute studied coral reefs in 2018. " * 5,
        }
        meta = []
        for doc_id, text in values.items():
            (docs / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            meta.append({"doc_id": doc_id, "path": f"docs/{doc_id}.txt", "sha256": hashlib.sha256(text.encode()).hexdigest()})
        write_jsonl(self.root / "corpus/documents.jsonl", meta)
        self.cfg = load_settings("configs/baseline2_agent_deepseek_flash.json")
        self.cfg.update(
            index_dir=str(self.root / "index"),
            dimensions=2,
            chunk_chars=200,
            overlap_chars=30,
            embedding_workers=1,
            bm25_top_k=10,
            dense_top_k=10,
            agent_search_rerank_candidates=6,
            agent_max_tool_calls=4,
        )

        class IndexEmbedAPI:
            def __init__(self, cfg, **kwargs):
                self.events = []
            def embed(self, texts, query=False):
                return np.array([[1.0, 0.0] if "Orion" in t else [0.0, 1.0] for t in texts], dtype=np.float32)
            def usage(self):
                return {"api_requests": 1, "model_input_tokens": 10, "model_output_tokens": 0, "estimated_cost_cny": None, "token_notes": "synthetic"}

        self.patch = patch("retrieval.index.ROOT", self.root)
        self.patch.start()
        with patch("retrieval.index.APIClient", IndexEmbedAPI):
            build_index(self.cfg)
        self.index = HybridIndex(self.cfg)
        self.corpus = Corpus(self.root / "corpus")
        self.question = {"id": "q1", "question": "Which university employed the Orion astronomer?"}

    def tearDown(self):
        self.index.close()
        self.patch.stop()
        self.temp.cleanup()

    def _run(self, responses, fail_on_rerank=False, name="run"):
        trace = self.root / name / "q1.jsonl"
        trace.parent.mkdir()
        tools = CorpusTools(self.corpus, "q1", POLICY, trace, method_type="agent")
        client = ScriptedAgentAPI(self.cfg, responses, fail_on_rerank=fail_on_rerank)
        # Attach audit callback the same way BasicAgentSession would if it constructed client.
        result = RetrievalPipeline(self.cfg, self.index).solve(self.question, tools, "agent_basic", client=client)
        result["id"] = "q1"
        result["usage"].update(
            tool_calls=count_model_tool_calls(tools.trace),
            trace_events=len(tools.trace),
            elapsed_seconds=0.1,
            tool_calls_complete=True,
        )
        errors = validate_results([self.question], [result], self.corpus, POLICY, trace.parent, "agent")
        self.assertEqual(errors, [])
        return result, tools, client

    def test_search_read_and_verified_answer_pass_agent_protocol(self):
        responses = [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": "Orion astronomer"})}}],
                },
            },
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_doc", "arguments": json.dumps({"doc_id": "d1", "start": 0, "max_chars": 500})}}],
                },
            },
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "answer": "Orion University",
                        "doc_ids": ["d1", "d2"],
                        "evidence": [{"doc_id": "d1", "quote": self.d1_quote}],
                    }),
                },
            },
        ]
        result, tools, _ = self._run(responses, name="ok_run")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "Orion University")
        self.assertEqual(result["doc_ids"][0], "d1")
        self.assertEqual(result["usage"]["tool_calls"], 2)
        model_events = [e for e in tools.trace if e["event_type"] == "model_tool"]
        self.assertEqual([e["tool"] for e in model_events], ["search", "read_doc"])

    def test_invented_quote_is_rejected_and_falls_back_to_no_answer(self):
        responses = [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": "Orion"})}}],
                },
            },
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "answer": "Orion University",
                        "doc_ids": ["d1"],
                        "evidence": [{"doc_id": "d1", "quote": "This invented quote is not in d1 at all."}],
                    }),
                },
            },
        ]
        result, _, _ = self._run(responses, name="bad_quote")
        self.assertEqual(result["status"], "no_answer")
        self.assertEqual(result["answer"], "")
        self.assertIn("d1", result["doc_ids"])
        self.assertTrue(result["evidence"])

    def test_budget_exhaustion_triggers_forced_finalization(self):
        self.cfg["agent_max_tool_calls"] = 2
        call_resp = {
            "finish_reason": "tool_calls",
            "message": {
                "content": "",
                "tool_calls": [{"id": "c", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": "Orion"})}}],
            },
        }
        final_resp = {
            "finish_reason": "stop",
            "message": {
                "content": json.dumps({
                    "answer": "Orion University",
                    "doc_ids": ["d1"],
                    "evidence": [{"doc_id": "d1", "quote": self.d1_quote}],
                }),
            },
        }
        result, _, client = self._run([call_resp, call_resp, final_resp], name="budget_run")
        self.assertEqual(result["usage"]["tool_calls"], 2)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(client.calls[-1]["json_mode"])
        self.assertIsNone(client.calls[-1]["tools"])

    def test_timeout_preserves_observed_documents(self):
        responses = [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": "Orion"})}}],
                },
            },
        ]
        result, _, _ = self._run(responses, fail_on_rerank=True, name="timeout_run")
        self.assertEqual(result["status"], "timeout")
        self.assertEqual(result["answer"], "")


if __name__ == "__main__":
    unittest.main()

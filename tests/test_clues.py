import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ir2026 import Corpus, CorpusTools, POLICY, validate_results, write_jsonl
from retrieval.clues import ClueWorkflow, source_units
from retrieval.pipeline import QuerySession, RetrievalPipeline
from retrieval.settings import load_settings
from retrieval.settings import public_settings, fingerprint


class ClueWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "docs").mkdir()
        self.text = "Orion Institute is located in Chile. It was founded in 1910.\n" * 5
        (self.root / "docs/d1.txt").write_text(self.text)
        write_jsonl(self.root / "documents.jsonl", [{"doc_id": "d1", "path": "docs/d1.txt"}])
        self.corpus = Corpus(self.root)
        self.cfg = {**load_settings(), "candidate_strategy": "rrf", "context_strategy": "leaf"}
        self.chunk = {"chunk_id": 1, "doc_id": "d1", "start": 0, "end": len(self.text),
                      "text": self.text, "title": "Orion Institute"}
        self.index = SimpleNamespace(chunk=lambda cid: self.chunk,
                                     bm25=lambda q: [{"chunk_id": 1, "score": 1.0}],
                                     dense=lambda v: [{"chunk_id": 1, "score": 1.0}])
        self.tools = CorpusTools(self.corpus, "q", trace_path=self.root / "q.jsonl", method_type="retrieval")
        self.client = FakeClueAPI()
        self.session = QuerySession(self.cfg, self.index,
                                    {"id": "q", "question": "Name and country of the institute founded in 1910?"},
                                    self.tools, "clue_chain", self.client)

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_workflow_has_grounded_followup_and_complete_exact_answer(self):
        result = RetrievalPipeline(self.cfg, self.index).solve(self.session.question, self.tools,
                                                              "clue_chain", self.client)
        self.assertEqual(result["answer"], "Orion Institute; Chile")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(self.client.embedded_batches, [3, 1])
        stages = [x["tool"] for x in self.tools.trace]
        self.assertEqual(stages.count("entity_relation_verification"), 2)
        self.assertIn("evidence_aggregation", stages)
        for item in result["evidence"]:
            self.assertIn(item["text"], self.text)
        result["id"] = "q"
        result["usage"].update(tool_calls=0, trace_events=len(self.tools.trace), elapsed_seconds=1,
                                tool_calls_complete=True)
        self.assertEqual(validate_results([self.session.question], [result], self.corpus, POLICY,
                                         self.root, "retrieval"), [])

    def test_unknown_decisive_relationship_cannot_become_an_answer(self):
        self.client.unknown = True
        ClueWorkflow(self.session).run()
        self.assertEqual(self.session.result["status"], "no_answer")
        self.assertEqual(self.session.result["answer"], "")
        self.assertNotIn("structured_answer_generation", [x["tool"] for x in self.tools.trace])

    def test_missing_country_cannot_produce_a_partial_answer(self):
        self.client.missing_field = True
        ClueWorkflow(self.session).run()
        self.assertEqual(self.session.result["answer"], "")

    def test_generation_can_complete_a_field_omitted_by_verifier(self):
        self.cfg["clue_complete_fields_at_generation"] = True
        self.client.missing_field = True
        ClueWorkflow(self.session).run()
        self.assertEqual(self.session.result["answer"], "Orion Institute; Chile")
        self.assertEqual(self.session.result["status"], "ok")

    def test_field_completion_cannot_invent_an_unobserved_country(self):
        self.cfg["clue_complete_fields_at_generation"] = True
        self.client.missing_field = True
        self.client.completed_country = "Canada"
        ClueWorkflow(self.session).run()
        self.assertEqual(self.session.result["answer"], "")

    def test_fabricated_evidence_id_downgrades_a_supported_check(self):
        flow = ClueWorkflow(self.session)
        flow.make_plan()
        units = source_units("d1", self.text, 0, len(self.text))
        flow.units = {u["evidence_id"]: u for u in units}
        eid = units[0]["evidence_id"]
        data = {"entities": [{"id": "h1", "name": "Orion Institute", "fields": {},
                              "checks": [{"clue_id": "c1", "status": "supported",
                                          "evidence_ids": [eid, "fabricated"]}]}]}
        cleaned, _ = flow.clean_assessments(data, set(flow.units))
        self.assertEqual(cleaned[0]["checks"][0]["status"], "unknown")

    def test_unobserved_entity_and_unobserved_country_are_rejected(self):
        flow = ClueWorkflow(self.session)
        flow.make_plan()
        units = source_units("d1", self.text, 0, len(self.text))
        flow.units = {u["evidence_id"]: u for u in units}
        eid = units[0]["evidence_id"]
        data = {"entities": [{"name": "Imaginary Institute", "fields": {}, "checks": []},
                              {"name": "Orion Institute", "fields": {
                                  "country": {"value": "Canada", "evidence_ids": [eid]}}, "checks": []}]}
        cleaned, rejected = flow.clean_assessments(data, set(flow.units))
        self.assertEqual(len(rejected), 1)
        self.assertNotIn("country", cleaned[0]["fields"])

    def test_source_units_keep_original_offsets_and_stable_ids(self):
        text = "Exact original sentence.\n" * 90
        units = source_units("d", text, 50, len(text) - 20, 600)
        self.assertEqual(units, source_units("d", text, 50, len(text) - 20, 600))
        for u in units:
            self.assertEqual(text[u["start"]:u["end"]], u["text"])
            self.assertTrue(20 <= len(u["text"]) <= 600)

    def test_answer_stage_ablation_preserves_final_clue_retrieval(self):
        from retrieval.replay import replay_pools
        ClueWorkflow(self.session).run()
        source = self.root / "source"
        (source / "traces").mkdir(parents=True)
        public = public_settings(self.cfg)
        info = {"variant": "clue_chain", "split": "train", "settings": public,
                "settings_fingerprint": fingerprint(public), "index_fingerprint": "synthetic",
                "limits": POLICY}
        (source / "run_info.json").write_text(json.dumps(info))
        write_jsonl(source / "questions.jsonl", [self.session.question])
        write_jsonl(source / "traces/q.jsonl", self.tools.trace)
        self.index.manifest = {"fingerprint": "synthetic"}
        self.index.close = lambda: None
        with patch("retrieval.replay.HybridIndex", return_value=self.index), \
             patch("retrieval.replay.Corpus", return_value=self.corpus), \
             patch.object(QuerySession, "answer") as answer:
            destination = replay_pools(self.cfg, source, self.root / "ablation", answer_only=True)
        answer.assert_called_once()
        events = [json.loads(s) for s in (destination / "traces/q.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["tool"] in ("bm25_search", "dense_search") for e in events), 8)
        self.assertEqual(events[-1]["tool"], "rerank")
        self.assertTrue(events[-1]["arguments"]["cached"])
        with self.assertRaisesRegex(ValueError, "only --answer-only"):
            replay_pools(self.cfg, source, self.root / "invalid")


class FakeClueAPI:
    def __init__(self):
        self.embedded_batches = []
        self.requests = 0
        self.unknown = False
        self.missing_field = False
        self.completed_country = "Chile"

    def remaining(self):
        return 600

    def embed(self, texts, query=False):
        self.embedded_batches.append(len(texts))
        self.requests += 1
        return np.ones((len(texts), 2))

    def rerank(self, question, passages):
        self.requests += 1
        return [{"index": i, "relevance_score": 1.0} for i in range(len(passages))]

    def chat(self, system, user, max_tokens):
        self.requests += 1
        data = json.loads(user)
        if "max_conditions" in data:
            return {"fields": ["name", "country"], "clues": [
                {"id": "c1", "condition": "founded in 1910", "query": "institute founded 1910", "critical": True},
                {"id": "c2", "condition": "country", "query": "institute country 1910", "critical": True}]}
        if "sources" in data:
            eid = data["sources"][0]["units"][0]["evidence_id"]
            fields = {"name": {"value": "Orion Institute", "evidence_ids": [eid]}}
            if not self.missing_field:
                fields["country"] = {"value": "Chile", "evidence_ids": [eid]}
            entity = {"id": "h1", "name": "Orion Institute", "fields": fields,
                      "checks": [{"clue_id": c["id"], "status": "unknown" if self.unknown else "supported",
                                  "evidence_ids": [eid], "reason": "Original facts support this condition."}
                                 for c in data["plan"]["clues"]]}
            return {"entities": [entity], "followup_queries": [
                {"entity_id": "h1", "clue_id": "c2", "query": "Orion Institute country",
                 "anchor_evidence_ids": [eid]}] if data["pass"] == 1 else []}
        chosen = data["candidates"][0]
        if data.get("allow_field_completion"):
            eid = data["evidence"][0]["evidence_id"]
            return {"entity_id": chosen["id"], "fields": [
                {"name": "name", "value": "Orion Institute", "evidence_ids": [eid]},
                {"name": "country", "value": self.completed_country, "evidence_ids": [eid]}],
                "evidence_ids": [eid]}
        return {"entity_id": chosen["id"], "fields": [
            {"name": k, **chosen["fields"][k]} for k in data["plan"]["fields"]],
            "evidence_ids": chosen["evidence_ids"]}

    def usage(self):
        return {"api_requests": self.requests, "model_input_tokens": 5 * self.requests,
                "model_output_tokens": 2 * self.requests, "estimated_cost_cny": None}

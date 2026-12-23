"""Explicit real-API integration check; contains no course questions or labels."""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import time

from ir2026 import Corpus, CorpusTools, POLICY, validate_results, write_jsonl
from retrieval.index import HybridIndex, build_index, save_json
from retrieval.pipeline import RetrievalPipeline


def live_smoke(cfg, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new or empty smoke output directory")
    output.mkdir(parents=True, exist_ok=True)
    texts = {
        "synthetic_1": "title: Mira Vale fellowship\nMira Vale is an astronomer. She received the Horizon Fellowship in 2020. At that time she worked at Cedarbridge Observatory. The award recognized her research on variable stars.\n",
        "synthetic_2": "title: Leon Moss fellowship\nLeon Moss is a biologist who received the Horizon Fellowship in 2020. He worked at Pinehaven Institute and studied woodland habitats.\n",
        "synthetic_3": "title: Mira Vale career\nMira Vale joined Willowgate University in 2023, three years after receiving her Horizon Fellowship. Her previous employer was Cedarbridge Observatory.\n"
    }
    question = {"id": "synthetic_q1", "question": "Which institution employed astronomer Mira Vale when she received the Horizon Fellowship in 2020?"}
    with tempfile.TemporaryDirectory(prefix="ir-api-smoke-") as temp:
        root = Path(temp)
        (root / "corpus/docs").mkdir(parents=True)
        meta = []
        for doc_id, text in texts.items():
            (root / "corpus/docs" / f"{doc_id}.txt").write_text(text, encoding="utf-8")
            meta.append({"doc_id": doc_id, "path": f"docs/{doc_id}.txt", "sha256": hashlib.sha256(text.encode()).hexdigest()})
        write_jsonl(root / "corpus/documents.jsonl", meta)
        local_cfg = {**cfg, "index_dir": str(root / "index"), "embedding_workers": 1}
        # Switch only the index module's corpus root; the credential path stays at project root.
        import retrieval.index as index_module
        previous_root = index_module.ROOT
        index_module.ROOT = root
        try:
            manifest = build_index(local_cfg)
            index = HybridIndex(local_cfg)
            corpus = Corpus(root / "corpus")
            pipeline = RetrievalPipeline(local_cfg, index)
            summary = {"scope": "synthetic_real_api_integration_check",
                       "note": "Not a course benchmark result; no course labels used.",
                       "index_api_usage": manifest["embedding_usage"], "variants": []}
            for variant in ("baseline", "query_only", "feedback"):
                directory = output / variant
                directory.mkdir()
                (directory / "traces").mkdir()
                tools = CorpusTools(corpus, question["id"], trace_path=directory / "traces/synthetic_q1.jsonl", method_type="retrieval")
                result = pipeline.solve(question, tools, variant)
                result["id"] = question["id"]
                result["usage"].update(tool_calls=0, trace_events=len(tools.trace), tool_calls_complete=True,
                                        elapsed_seconds=round(time.monotonic() - tools.started, 4))
                write_jsonl(directory / "results.jsonl", [result])
                errors = validate_results([question], [result], corpus, POLICY, directory / "traces", "retrieval")
                item = {"variant": variant, "status": result["status"], "answer": result["answer"],
                        "format_errors": errors, "expected_answer_match": result["answer"] == "Cedarbridge Observatory",
                        "usage": result["usage"]}
                summary["variants"].append(item)
                save_json(output / "summary.json", summary)
                print(f"真实 API 合成数据检查：{variant} status={result['status']} format_errors={len(errors)}", flush=True)
            index.close()
            # Keep the tiny synthetic source for inspecting quotes after the temporary index is removed.
            write_jsonl(output / "synthetic_sources.jsonl", [{"doc_id": d, "text": t} for d, t in texts.items()])
            write_jsonl(output / "synthetic_questions.jsonl", [question])
            if any(v["format_errors"] or v["status"] != "ok" or not v["expected_answer_match"] for v in summary["variants"]):
                raise ValueError("Real API smoke check failed; inspect summary.json and traces")
        finally:
            index_module.ROOT = previous_root
    print(f"完整 API 调用链已验证：{output / 'summary.json'}")

"""Matched 2x2 stage trial, sharing recall and charged rerank calls. No labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time

from ir2026 import Corpus, CorpusTools, read_jsonl, write_jsonl
from retrieval.api import QueryTimeout, redact
from retrieval.branch_reader import BranchReader
from retrieval.cli import alarm_handler, summarize_run, validate_and_evaluate
from retrieval.index import HybridIndex, save_json
from retrieval.pipeline import QuerySession
from retrieval.settings import ROOT, fingerprint, load_settings, local_path, public_settings

VARIANTS = {"global_plain": (False, False), "branch_plain": (True, False),
            "global_structured": (False, True), "branch_structured": (True, True)}


def experiment(cfg, source, output):
    source, output = Path(source), Path(output)
    original = json.loads((source / "run_info.json").read_text())
    if original["split"] not in ("train", "dev") or original["variant"] != "feedback":
        raise ValueError("Factorial trial requires a train/dev feedback source")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new trial directory")
    # Index/model/base retrieval/ordinary answer settings must all be unchanged.
    new_fields = {"branch_rerank_enabled", "structured_reader_enabled", "branch_global_seed",
                  "reader_documents", "reader_header_chars", "reader_context_chars",
                  "reader_navigation_chars", "reader_unit_chars", "experiment_label"}
    public = public_settings(cfg)
    for key in set(public) | set(original["settings"]):
        if key not in new_fields and public.get(key) != original["settings"].get(key):
            raise ValueError(f"Base experiment setting changed: {key}")
    questions = read_jsonl(source / "questions.jsonl")
    traces = {}
    for q in questions:
        events = read_jsonl(source / "traces" / f'{q["id"]}.jsonl')
        recall = [e for e in events if e["tool"] in ("bm25_search", "dense_search")]
        fusions = [e for e in events if e["tool"] == "rrf_fusion"]
        rewrites = [e for e in events if e["tool"] == "query_rewrite"]
        if len(recall) != 2 * (1 + cfg["expansion_queries"]) or not fusions or not rewrites:
            raise ValueError(f'Incomplete source stages for {q["id"]}')
        traces[q["id"]] = (recall, fusions[-1], rewrites[-1]["output"]["queries"])
    index = HybridIndex(cfg, dense=False)
    if index.manifest["fingerprint"] != original["index_fingerprint"]:
        index.close()
        raise ValueError("Index mismatch")
    output.mkdir(parents=True)
    (output / "shared_ranking/traces").mkdir(parents=True)
    source_code = {name: fingerprint((ROOT / "retrieval" / name).read_text())
                   for name in ("branch_reader.py", "branch_experiment.py", "pipeline.py", "api.py")}
    save_json(output / "experiment.json", {"source_run": str(source.resolve()), "settings": public,
              "query_ids": [q["id"] for q in questions], "split": original["split"],
              "code_fingerprints": source_code, "design": VARIANTS,
              "resource_scope": "Fresh global/branch reranks shared once across arms; each arm reruns its answer. Recall cached."})
    results = {name: [] for name in VARIANTS}
    shared_results = []
    for name, (branch, reader) in VARIANTS.items():
        directory = output / name
        (directory / "traces").mkdir(parents=True)
        settings = {**public, "branch_rerank_enabled": branch, "structured_reader_enabled": reader,
                    "experiment_label": name}
        info = {**original, "mode": "demo", "method": "branch-reader-factorial", "variant": name,
                "settings": settings, "settings_fingerprint": fingerprint(settings),
                "source_run": str(source.resolve()), "cached_recall": True, "cached_rerank": True,
                "factorial_trial": True, "code_fingerprints": source_code,
                "resource_scope": "Only this arm's answer calls; fresh shared rankings separately charged under ../shared_ranking",
                "entrypoint": "python -m retrieval.branch_experiment"}
        save_json(directory / "run_info.json", info)
        write_jsonl(directory / "questions.jsonl", questions)
    corpus = Corpus(ROOT / "corpus")
    previous = signal.signal(signal.SIGALRM, alarm_handler)
    try:
        for number, q in enumerate(questions, 1):
            recall, fusion, queries = traces[q["id"]]
            shared_tools = CorpusTools(corpus, q["id"], original["limits"],
                                       output / "shared_ranking/traces" / f'{q["id"]}.jsonl', method_type="retrieval")
            shared = QuerySession(cfg, index, q, shared_tools, "branch_reader")
            signal.setitimer(signal.ITIMER_REAL, original["limits"]["max_seconds"])
            shared_error = None
            try:
                candidates = shared.enrich(fusion["output"]["hits"])
                global_ranked = shared.rerank(candidates)
                branch_ranked = BranchReader(shared).rerank_branches(candidates, global_ranked, queries)
            except Exception as exc:
                shared_error = redact(f"{type(exc).__name__}: {exc}")
                global_ranked = branch_ranked = []
                shared_tools._record("pipeline_failure", {}, {"error": shared_error}, [], time.monotonic(), error=shared_error)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            shared_results.append({"id": q["id"], "status": "error" if shared_error else "ok",
                "usage": {**shared.client.usage(), "elapsed_seconds": round(time.monotonic() - shared_tools.started, 4)}})
            write_jsonl(output / "shared_ranking/usage.jsonl", shared_results)
            save_json(output / "shared_ranking/resource_summary.json", summarize_run(shared_results))
            for name, (branch, reader) in VARIANTS.items():
                directory = output / name
                tools = CorpusTools(corpus, q["id"], original["limits"], directory / "traces" / f'{q["id"]}.jsonl', method_type="retrieval")
                arm_cfg = {**cfg, "branch_rerank_enabled": branch, "structured_reader_enabled": reader}
                session = QuerySession(arm_cfg, index, q, tools, "branch_reader")
                signal.setitimer(signal.ITIMER_REAL, original["limits"]["max_seconds"])
                try:
                    if shared_error:
                        raise APITrialError(shared_error)
                    for event in [*recall, fusion]:
                        session.log(event["tool"], {**event["arguments"], "cached": True}, event["output"],
                                    event["doc_ids"], time.monotonic())
                    ranked = branch_ranked if branch else global_ranked
                    session.log("selected_ranking", {"branch_rerank": branch, "cached_shared_ranking": True},
                                {"hits": session.summary(ranked)}, [h["doc_id"] for h in ranked], time.monotonic())
                    session.publish(ranked)
                    if reader:
                        BranchReader(session).answer(ranked, candidates)
                    else:
                        session.answer(ranked)
                except Exception as exc:
                    error = redact(f"{type(exc).__name__}: {exc}")
                    session.result.update(answer="", status="timeout" if isinstance(exc, (QueryTimeout, TimeoutError)) else "error", error=error)
                    tools._record("pipeline_failure", {}, {"error": error}, [], time.monotonic(), error=error)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                session.result.update(id=q["id"], usage={**session.client.usage(), "elapsed_seconds": round(time.monotonic() - tools.started, 4),
                                      "tool_calls": 0, "trace_events": len(tools.trace), "tool_calls_complete": True})
                results[name].append(session.result)
                write_jsonl(directory / "results.jsonl", results[name])
                save_json(directory / "resource_summary.json", summarize_run(results[name]))
                print(f'{number}/{len(questions)} {name} id={q["id"]} {session.result["status"]} {session.result["answer"][:100]}', flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        index.close()
    for name in VARIANTS:
        validate_and_evaluate(output / name, original["split"], original["partial_run"])
    return output


class APITrialError(RuntimeError):
    pass


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    experiment(load_settings(a.config), local_path(a.source), local_path(a.output))

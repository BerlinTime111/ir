"""Matched evidence-selection experiment; no labels until separate evaluation."""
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

ARMS = {"fixed": "off", "adjacent": "adjacent", "search": "search"}
LOCAL_FIELDS = {"reader_local_mode", "reader_local_extra_chars", "reader_local_window_chars", "experiment_label"}


def experiment(cfg, source, output):
    source, output = Path(source), Path(output)
    old = json.loads((source / "run_info.json").read_text())
    if old["split"] not in ("train", "dev"):
        raise ValueError("Evidence replay is limited to train/dev")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory")
    public = public_settings(cfg)
    changed = {k for k in set(public) | set(old["settings"]) if public.get(k) != old["settings"].get(k)}
    if changed - LOCAL_FIELDS:
        raise ValueError(f"Base settings changed: {sorted(changed - LOCAL_FIELDS)}")
    questions = read_jsonl(source / "questions.jsonl")
    cached = {}
    for q in questions:
        events = read_jsonl(source / "traces" / f'{q["id"]}.jsonl')
        fusion = [e for e in events if e["tool"] == "rrf_fusion"][-1]
        ranks = [e for e in events if e["tool"] == "selected_ranking"] or [e for e in events if e["tool"] == "rerank"]
        if not ranks or ranks[-1].get("error"):
            raise ValueError("Source has no complete ranking")
        if ranks[-1]["arguments"].get("branch_rerank", False):
            raise ValueError("This experiment fixes global ranking")
        recall = [e for e in events if e["tool"] in ("bm25_search", "dense_search")]
        cached[q["id"]] = (recall, fusion, ranks[-1])
    index = HybridIndex(cfg, dense=False)
    if index.manifest["fingerprint"] != old["index_fingerprint"]:
        index.close()
        raise ValueError("Index changed")
    fingerprints = {name: fingerprint((ROOT / "retrieval" / name).read_text()) for name in
                    ("intradoc.py", "intradoc_experiment.py", "branch_reader.py", "pipeline.py", "api.py")}
    output.mkdir(parents=True)
    save_json(output / "experiment.json", {"source_run": str(source.resolve()), "split": old["split"],
              "settings": public, "code_fingerprints": fingerprints, "arms": ARMS,
              "query_ids": [q["id"] for q in questions],
              "resource_scope": "Only new evidence selection and answer calls; cached recall and ranking excluded"})
    for name, mode in ARMS.items():
        directory = output / name
        (directory / "traces").mkdir(parents=True)
        settings = {**public, "reader_local_mode": mode}
        save_json(directory / "run_info.json", {**old, "mode": "demo", "method": "intradoc-stage-trial",
                  "variant": name, "settings": settings, "settings_fingerprint": fingerprint(settings),
                  "source_run": str(source.resolve()), "cached_recall": True, "cached_rerank": True,
                  "code_fingerprints": fingerprints,
                  "resource_scope": "New document-local evidence selection and answer calls only",
                  "entrypoint": "python -m retrieval.intradoc_experiment"})
        write_jsonl(directory / "questions.jsonl", questions)
    results = {name: [] for name in ARMS}
    corpus = Corpus(ROOT / "corpus")
    previous = signal.signal(signal.SIGALRM, alarm_handler)
    try:
        for number, q in enumerate(questions, 1):
            recall, fusion, ranking = cached[q["id"]]
            for name, mode in ARMS.items():
                directory = output / name
                tools = CorpusTools(corpus, q["id"], old["limits"], directory / "traces" / f'{q["id"]}.jsonl', method_type="retrieval")
                s = QuerySession({**cfg, "reader_local_mode": mode}, index, q, tools, "branch_reader")
                signal.setitimer(signal.ITIMER_REAL, old["limits"]["max_seconds"])
                try:
                    for event in [*recall, fusion]:
                        s.log(event["tool"], {**event["arguments"], "cached": True}, event["output"], event["doc_ids"], time.monotonic())
                    ranked = s.enrich(ranking["output"]["hits"])
                    candidates = s.enrich(fusion["output"]["hits"])
                    s.log("selected_ranking", {"cached": True}, {"hits": s.summary(ranked)}, [h["doc_id"] for h in ranked], time.monotonic())
                    s.publish(ranked)
                    BranchReader(s).answer(ranked, candidates)
                except Exception as exc:
                    error = redact(f"{type(exc).__name__}: {exc}")
                    s.result.update(answer="", status="timeout" if isinstance(exc, (QueryTimeout, TimeoutError)) else "error", error=error)
                    tools._record("pipeline_failure", {}, {"error": error}, [], time.monotonic(), error=error)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                s.result.update(id=q["id"], usage={**s.client.usage(), "tool_calls": 0,
                    "trace_events": len(tools.trace), "tool_calls_complete": True,
                    "elapsed_seconds": round(time.monotonic() - tools.started, 4)})
                results[name].append(s.result)
                write_jsonl(directory / "results.jsonl", results[name])
                save_json(directory / "resource_summary.json", summarize_run(results[name]))
                print(f'{number}/{len(questions)} {name} {q["id"]} {s.result["status"]} {s.result["answer"][:110]}', flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        index.close()
    for name in ARMS:
        validate_and_evaluate(output / name, old["split"], old["partial_run"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/retrieval_intradoc.json")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    experiment(load_settings(args.config), local_path(args.source), local_path(args.output))

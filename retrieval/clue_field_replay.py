"""Replay only aggregation and complete-field generation on saved clue assessments."""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

from ir2026 import Corpus, CorpusTools, read_jsonl, write_jsonl
from retrieval.api import QueryTimeout, redact
from retrieval.cli import alarm_handler, summarize_run
from retrieval.clues import ClueWorkflow
from retrieval.index import HybridIndex, save_json
from retrieval.pipeline import QuerySession
from retrieval.settings import ROOT, fingerprint, public_settings


def replay_fields(cfg, source, output):
    source, output = Path(source), Path(output)
    original = json.loads((source / "run_info.json").read_text())
    if original.get("variant") != "clue_chain" or original["split"] not in ("train", "dev"):
        raise ValueError("Field replay requires a train/dev clue_chain run")
    if not cfg.get("clue_complete_fields_at_generation"):
        raise ValueError("Field replay requires complete-field generation enabled")
    public = public_settings(cfg)
    changed = {k for k in set(public) | set(original["settings"])
               if public.get(k) != original["settings"].get(k)}
    if changed - {"clue_complete_fields_at_generation", "experiment_label"}:
        raise ValueError("Field replay may change only the field-completion flag and experiment label")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Field replay requires an empty output directory")
    questions = read_jsonl(source / "questions.jsonl")
    saved = {}
    for q in questions:
        events = read_jsonl(source / "traces" / f'{q["id"]}.jsonl')
        stages = {}
        for tool in ("condition_plan", "rerank", "clue_evidence_read", "verification_grounding"):
            matches = [e for e in events if e["tool"] == tool and not e.get("error")]
            if not matches:
                raise ValueError(f'Missing {tool} for {q["id"]}')
            stages[tool] = matches[-1]
        saved[q["id"]] = stages
    index = HybridIndex(cfg, dense=False)
    try:
        if index.manifest["fingerprint"] != original["index_fingerprint"]:
            raise ValueError("Field replay requires the original index")
        info = {**original, "mode": "demo", "method": "cached-clue-field-completion-repair",
                "settings": public, "settings_fingerprint": fingerprint(public),
                "source_run": str(source.resolve()), "cached_recall": True, "cached_rerank": True,
                "cached_verification": True, "changed_settings": sorted(changed),
                "resource_scope": "Only new aggregation and final field completion; prior retrieval and assessments cached.",
                "entrypoint": "bash run.sh replay --clue-fields"}
        output.mkdir(parents=True)
        (output / "traces").mkdir()
        save_json(output / "run_info.json", info)
        write_jsonl(output / "questions.jsonl", questions)
        results = []
        corpus = Corpus(ROOT / "corpus")
        previous = signal.signal(signal.SIGALRM, alarm_handler)
        try:
            for n, q in enumerate(questions, 1):
                path = output / "traces" / f'{q["id"]}.jsonl'
                write_jsonl(path, [])
                tools = CorpusTools(corpus, q["id"], original["limits"], path, method_type="retrieval")
                session = QuerySession(cfg, index, q, tools, "clue_chain")
                signal.setitimer(signal.ITIMER_REAL, original["limits"]["max_seconds"])
                try:
                    stages = saved[q["id"]]
                    for event in stages.values():
                        session.log(event["tool"], {**event["arguments"], "cached": True,
                                                    "source_run": str(source.resolve())},
                                    event["output"], event["doc_ids"], time.monotonic())
                    ranked = session.enrich(stages["rerank"]["output"]["hits"])
                    session.publish(ranked)
                    flow = ClueWorkflow(session)
                    flow.plan = stages["condition_plan"]["output"]
                    flow.sources = stages["clue_evidence_read"]["output"]["sources"]
                    flow.units = {u["evidence_id"]: u for s in flow.sources for u in s["units"]}
                    # Reuse the exact semantic assessments; only the field stage changes.
                    entities = stages["verification_grounding"]["output"]["entities"]
                    flow.final_answer(flow.aggregate(entities, ranked))
                except Exception as exc:
                    status = "timeout" if isinstance(exc, (QueryTimeout, TimeoutError)) else "error"
                    error = redact(f"{type(exc).__name__}: {exc}")
                    session.result.update(answer="", status=status, error=error)
                    tools._record("pipeline_failure", {}, {"error": error}, [], time.monotonic(), error=error)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                session.result.update(id=q["id"], usage={**session.client.usage(), "tool_calls": 0,
                                     "trace_events": len(tools.trace), "tool_calls_complete": True,
                                     "elapsed_seconds": round(time.monotonic() - tools.started, 4)})
                results.append(session.result)
                write_jsonl(output / "results.jsonl", results)
                save_json(output / "resource_summary.json", summarize_run(results))
                print(f'field-replay {n}/{len(questions)} id={q["id"]} status={session.result["status"]}', flush=True)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    finally:
        index.close()
    return output

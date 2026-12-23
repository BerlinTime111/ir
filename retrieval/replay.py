"""Diagnostic replay of saved recall pools; never reads labels or runs on test.

Only candidate selection may change. Query generation and retrieval are held
fixed, so this is a stage ablation, not an end-to-end runtime measurement.
"""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

from ir2026 import Corpus, CorpusTools, read_jsonl, write_jsonl
from retrieval.api import QueryTimeout, redact
from retrieval.cli import alarm_handler, summarize_run
from retrieval.index import HybridIndex, save_json
from retrieval.pipeline import QuerySession
from retrieval.settings import ROOT, fingerprint, public_settings


def replay_pools(cfg, source, output, answer_only=False, hierarchy_trial=False):
    source, output = Path(source), Path(output)
    original = json.loads((source / "run_info.json").read_text())
    if original["split"] not in ("train", "dev"):
        raise ValueError("Cached diagnostic replay is limited to train/dev")
    if answer_only and hierarchy_trial:
        raise ValueError("Hierarchy trial must rerank the transformed candidates")
    original_settings = original["settings"]
    public = public_settings(cfg)
    allowed_changes = ({"answer_documents", "answer_style", "answer_select_documents", "answer_max_tokens"}
                       if answer_only else {"candidate_strategy", "rerank_candidates"})
    if hierarchy_trial:
        allowed_changes = {"context_strategy", "hierarchy_dir", "hierarchy_l2_children", "hierarchy_hit_top_k",
                           "hierarchy_min_hits", "hierarchy_coverage_threshold", "hierarchy_root_threshold",
                           "hierarchy_max_chars", "answer_chars_per_document", "answer_style", "answer_max_tokens"}
        allowed_changes |= {"hierarchy_layout", "hierarchy_section_max_chars", "hierarchy_support_strategy",
                            "hierarchy_branch_top_k", "hierarchy_parent_candidates", "candidate_strategy",
                            "branch_seed_candidates", "rerank_candidates", "experiment_label"}
    changed = {k for k in set(public) | set(original_settings)
               if public.get(k) != original_settings.get(k)}
    if changed - allowed_changes:
        raise ValueError("Replay may change only " + "/".join(sorted(allowed_changes)))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Replay output must be empty; original results are preserved")
    questions = read_jsonl(source / "questions.jsonl")
    pools = {}
    expected = 2 if original["variant"] == "baseline" else 2 * (1 + cfg["expansion_queries"])
    if original["variant"] == "clue_chain" and not answer_only:
        raise ValueError("Clue workflow replay supports only --answer-only; rerun full retrieval for other changes")
    if original["variant"] not in ("baseline", "query_only", "feedback", "clue_chain"):
        raise ValueError("Replay requires a hybrid retrieval source")
    for q in questions:
        events = read_jsonl(source / "traces" / f'{q["id"]}.jsonl')
        recalled = [e for e in events if e["tool"] in ("bm25_search", "dense_search")]
        if original["variant"] == "clue_chain":
            plans = [e for e in events if e["tool"] == "condition_plan"]
            pairs = list(zip(recalled[::2], recalled[1::2]))
            valid = (len(plans) == 1 and len(recalled) % 2 == 0 and
                     2 <= len(pairs) <= 1 + cfg.get("clue_max_conditions", 5) + cfg.get("clue_followup_queries", 3) and
                     all(a["tool"] == "bm25_search" and b["tool"] == "dense_search" and
                         a["arguments"]["query"] == b["arguments"]["query"] and
                         a["arguments"].get("round") == b["arguments"].get("round") for a, b in pairs))
        else:
            valid = len(recalled) == expected
        if not valid or any(e.get("error") for e in recalled):
            raise ValueError(f'Incomplete recall log for {q["id"]}')
        reranked = [e for e in events if e["tool"] == "rerank"]
        if answer_only and (not reranked or reranked[-1].get("error")):
            raise ValueError(f'Incomplete rerank log for {q["id"]}')
        pools[q["id"]] = (recalled, reranked[-1] if answer_only else None)
    index = HybridIndex(cfg, dense=False)
    try:
        if index.manifest["fingerprint"] != original["index_fingerprint"]:
            raise ValueError("Replay requires the original index")
        hierarchy_manifest = index.hierarchy_index().manifest if hierarchy_trial else None
        output.mkdir(parents=True, exist_ok=True)
        (output / "traces").mkdir()
        info = {**original, "mode": "demo", "method": "cached-answer-stage-ablation" if answer_only else "cached-pool-stage-ablation",
                "settings": public, "settings_fingerprint": fingerprint(public),
                "cached_recall": True, "source_run": str(source.resolve()),
                "cached_rerank": answer_only,
                "hierarchy_trial": hierarchy_trial, "hierarchy_manifest": hierarchy_manifest,
                "source_settings_fingerprint": original["settings_fingerprint"],
                "changed_settings": sorted(changed),
                "resource_scope": ("Only new answer generation; excludes reused recall/rewrite/rerank costs and time."
                                   if answer_only else "Only new candidate selection, reranking and answer generation; excludes reused recall/rewrite costs and time."),
                "entrypoint": "bash run.sh replay"}
        save_json(output / "run_info.json", info)
        write_jsonl(output / "questions.jsonl", questions)
        results = []
        corpus = Corpus(ROOT / "corpus")
        previous_handler = signal.signal(signal.SIGALRM, alarm_handler)
        try:
            for n, q in enumerate(questions, 1):
                path = output / "traces" / f'{q["id"]}.jsonl'
                write_jsonl(path, [])
                tools = CorpusTools(corpus, q["id"], original["limits"], path, method_type="retrieval")
                session = QuerySession(cfg, index, q, tools, original["variant"])
                signal.setitimer(signal.ITIMER_REAL, original["limits"]["max_seconds"])
                try:
                    rankings = []
                    recalled, reranked = pools[q["id"]]
                    for event in recalled:
                        hits = event["output"]["hits"]
                        rankings.append(hits)
                        session.log(event["tool"], {**event["arguments"], "cached": True,
                                    "source_run": str(source.resolve())}, event["output"],
                                    [h["doc_id"] for h in hits], time.monotonic())
                    if answer_only:
                        session.log("rerank", {**reranked["arguments"], "cached": True,
                                    "source_run": str(source.resolve())}, reranked["output"],
                                    [h["doc_id"] for h in reranked["output"]["hits"]], time.monotonic())
                        ranked = session.enrich(reranked["output"]["hits"])
                        session.publish(ranked)
                    else:
                        ranked = session.rerank(session.candidates(rankings))
                    session.answer(ranked)
                except Exception as exc:
                    status = "timeout" if isinstance(exc, (QueryTimeout, TimeoutError)) else "error"
                    error = redact(f"{type(exc).__name__}: {exc}")
                    session.result.update(answer="", status=status, error=error)
                    tools._record("pipeline_failure", {"cached_recall": True}, {"error": error},
                                  [], time.monotonic(), error=error)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                session.result.update(id=q["id"], usage={**session.client.usage(),
                    "tool_calls": 0, "trace_events": len(tools.trace), "tool_calls_complete": True,
                    "elapsed_seconds": round(time.monotonic() - tools.started, 4)})
                results.append(session.result)
                write_jsonl(output / "results.jsonl", results)
                save_json(output / "resource_summary.json", summarize_run(results))
                print(f'replay {n}/{len(questions)} id={q["id"]} status={session.result["status"]}', flush=True)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
    finally:
        index.close()
    return output

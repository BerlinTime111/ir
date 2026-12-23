from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
import platform
import signal
import sys
import time

import numpy as np

from ir2026 import Corpus, CorpusTools, PROTOCOL_VERSION, count_model_tool_calls, load_policy, load_questions, read_jsonl, write_jsonl
from retrieval.api import APIClient, QueryTimeout, redact
from retrieval.index import HybridIndex, build_index, save_json
from retrieval.budget import EmbeddingBudget
from retrieval.pipeline import RetrievalPipeline
from retrieval.settings import ROOT, fingerprint, load_settings, local_path, public_settings

VARIANTS = ("bm25", "baseline", "query_only", "feedback", "clue_chain", "branch_reader", "agent_basic")
AGENT_VARIANTS = ("agent_basic",)


def alarm_handler(signum, frame):
    raise QueryTimeout("600-second query budget exhausted")


def summarize_run(results):
    elapsed = [r["usage"]["elapsed_seconds"] for r in results]
    inputs = [r["usage"].get("model_input_tokens") for r in results]
    outputs = [r["usage"].get("model_output_tokens") for r in results]
    costs = [r["usage"].get("estimated_cost_cny") for r in results]
    return {"queries": len(results), "statuses": dict(Counter(r["status"] for r in results)),
            "mean_elapsed_seconds": float(np.mean(elapsed)) if elapsed else 0,
            "p95_elapsed_seconds": float(np.percentile(elapsed, 95)) if elapsed else 0,
            "total_api_requests": sum(r["usage"].get("api_requests", 0) for r in results),
            "model_input_tokens": sum(inputs) if all(type(v) is int for v in inputs) else None,
            "model_output_tokens": sum(outputs) if all(type(v) is int for v in outputs) else None,
            "estimated_cost_cny": sum(costs) if all(v is not None for v in costs) else None}


def run_questions(cfg, split, variant, output, limit=None, resume=False, offset=0):
    output = local_path(output)
    policy = load_policy(ROOT / "configs/default.json")
    questions = load_questions(ROOT / "datas" / f"{split}.jsonl")
    full_count = len(questions)
    if type(offset) is not int or offset < 0 or offset >= full_count:
        raise ValueError("offset must be within the question split")
    if split == "test" and offset:
        raise ValueError("Test runs must start at the first question")
    questions = questions[offset:]
    if limit is not None:
        questions = questions[:limit]
    if split == "test" and limit is not None:
        raise ValueError("Run all 50 test questions; partial tests are not supported")
    started = time.monotonic()
    index = HybridIndex(cfg, dense=variant != "bm25")
    corpus = Corpus(ROOT / "corpus")
    startup_seconds = time.monotonic() - started
    model = None if variant == "bm25" else ";".join([cfg["embedding_model"], cfg["rerank_model"], cfg["chat_model"]])
    method_type = "agent" if variant in AGENT_VARIANTS else "retrieval"
    method_name = "agent-basic-v1" if variant == "agent_basic" else f"hybrid-api-v1-{variant}"
    public = public_settings(cfg)
    info = {"release": policy["release"], "protocol_version": PROTOCOL_VERSION, "mode": "coursework",
            "method": method_name, "method_type": method_type, "model": model,
            "agent_module": "agent.solution", "split": split, "queries": len(questions),
            "full_split_queries": full_count, "partial_run": len(questions) != full_count,
            "limits": policy["limits"], "variant": variant, "settings": public,
            "settings_fingerprint": fingerprint(public), "index_fingerprint": index.manifest["fingerprint"],
            "index_manifest": index.manifest, "startup_seconds": startup_seconds,
            "python": platform.python_version(), "numpy": importlib.metadata.version("numpy"),
            "platform": platform.platform(), "entrypoint": "bash run.sh run",
            "query_ids": [q["id"] for q in questions]}
    results = []
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise ValueError("Output directory is not empty; choose a new directory or --resume")
        old = json.loads((output / "run_info.json").read_text())
        for field in ("settings_fingerprint", "index_fingerprint", "split", "variant", "query_ids"):
            if old.get(field) != info[field]:
                raise ValueError(f"Cannot resume: {field} changed")
        results = read_jsonl(output / "results.jsonl") if (output / "results.jsonl").exists() else []
        ids = [r["id"] for r in results]
        if len(set(ids)) != len(ids) or not set(ids) <= set(info["query_ids"]):
            raise ValueError("Cannot resume invalid result IDs")
        info = old
    output.mkdir(parents=True, exist_ok=True)
    (output / "traces").mkdir(exist_ok=True)
    save_json(output / "run_info.json", info)
    write_jsonl(output / "questions.jsonl", questions)
    write_jsonl(output / "results.jsonl", results)
    done = {r["id"] for r in results}
    pipeline = RetrievalPipeline(cfg, index)
    previous_handler = signal.signal(signal.SIGALRM, alarm_handler)
    try:
        for number, q in enumerate(questions, 1):
            if q["id"] in done:
                continue
            trace_path = output / "traces" / f'{q["id"]}.jsonl'
            write_jsonl(trace_path, [])
            tools = CorpusTools(corpus, q["id"], policy["limits"], trace_path, method_type=method_type)
            signal.setitimer(signal.ITIMER_REAL, policy["limits"]["max_seconds"])
            try:
                result = pipeline.solve(q, tools, variant)
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            result["id"] = q["id"]
            tool_calls = count_model_tool_calls(tools.trace) if method_type == "agent" else 0
            result["usage"].update(tool_calls=tool_calls, trace_events=len(tools.trace), tool_calls_complete=True,
                                    elapsed_seconds=round(time.monotonic() - tools.started, 4))
            results.append(result)
            write_jsonl(output / "results.jsonl", results)
            save_json(output / "resource_summary.json", summarize_run(results))
            print(f'{variant} {number}/{len(questions)} id={q["id"]} status={result["status"]} '
                  f'tools={tool_calls} docs={len(result["doc_ids"])} time={result["usage"]["elapsed_seconds"]:.1f}s', flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        index.close()
    print(f"结果目录：{output}", flush=True)
    return output


def validate_and_evaluate(directory, split, partial=False):
    # Label access happens only in this separate offline evaluation process.
    import subprocess
    check = [sys.executable, str(ROOT / "check_results.py"), "--split", split, "--run-dir", str(directory)]
    if partial:
        check += ["--questions", str(directory / "questions.jsonl")]
    else:
        check += ["--submission"]
    subprocess.run(check, check=True, cwd=ROOT)
    if split != "test":
        command = [sys.executable, str(ROOT / "evaluate.py"), "--split", split, "--run-dir", str(directory)]
        if partial:
            command += ["--allow-subset"]
        subprocess.run(command, check=True, cwd=ROOT)


def doctor(cfg):
    client = APIClient(cfg)
    vector = client.embed(["Paris is the capital of France."])
    ranking = client.rerank("What is the capital of France?", ["Paris is the capital of France.",
                                                             "Berlin is the capital of Germany."])
    chat = client.chat("Return JSON only.", 'Return {"ready":true}.', 40)
    if ranking[0]["index"] != 0 or chat.get("ready") is not True:
        raise ValueError("API smoke check returned unexpected content")
    print(json.dumps({"embedding_dimensions": vector.shape[1], "rerank_ready": True,
                      "chat_ready": True, "models": [cfg["embedding_model"], cfg["rerank_model"], cfg["chat_model"]],
                      "usage": client.usage()}, ensure_ascii=False, indent=2))


def index_status(cfg):
    directory = local_path(cfg["index_dir"])
    manifest = json.loads((directory / "manifest.json").read_text())
    completed = int(np.load(directory / "completed.npy", mmap_mode="r").sum())
    budget = EmbeddingBudget(directory / "embedding_budget.jsonl", cfg["embedding_budget_cny"],
                             cfg["prices_cny_per_million_tokens"]["embedding_input"])
    print(json.dumps({"index_dir": str(directory), "model": cfg["embedding_model"],
                      "completed_chunks": completed, "total_chunks": manifest["chunks"],
                      "percent": round(completed / manifest["chunks"] * 100, 2),
                      "ready_for_hybrid_retrieval": manifest["embedding_complete"],
                      "budget": budget.summary()}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Hybrid retrieval and controlled query-feedback experiments")
    parser.add_argument("--config", default=str(ROOT / "configs/retrieval.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check three APIs using synthetic text")
    commands.add_parser("status", help="Show current index progress and budget without calling APIs")
    smoke = commands.add_parser("smoke", help="Exercise all stages on a tiny synthetic corpus with real APIs")
    smoke.add_argument("--output", required=True)
    prepare = commands.add_parser("prepare", help="Build/resume the full corpus index")
    prepare.add_argument("--lexical-only", action="store_true")
    prepare.add_argument("--max-batches", type=int, help="Explicit limited API smoke build; incomplete index cannot run hybrid queries")
    run = commands.add_parser("run", help="Run one fixed method")
    run.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    run.add_argument("--variant", choices=VARIANTS, default="baseline")
    run.add_argument("--output", required=True)
    run.add_argument("--limit", type=int)
    run.add_argument("--offset", type=int, default=0, help="Skip this many train/dev questions")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--evaluate", action="store_true")
    experiments = commands.add_parser("experiments", help="Run matched baseline/ablation/improvement")
    experiments.add_argument("--split", choices=("train", "dev"), default="dev")
    experiments.add_argument("--output", required=True)
    experiments.add_argument("--limit", type=int)
    experiments.add_argument("--resume", action="store_true")
    replay = commands.add_parser("replay", help="Diagnose candidate selection with cached train/dev recall pools")
    replay.add_argument("--source", required=True)
    replay.add_argument("--output", required=True)
    replay.add_argument("--evaluate", action="store_true")
    replay.add_argument("--answer-only", action="store_true", help="Reuse saved reranking too; diagnose evidence reading only")
    replay.add_argument("--hierarchy", action="store_true", help="Compare leaf/fixed/auto contexts on identical saved recall")
    replay.add_argument("--clue-fields", action="store_true", help="Reuse clue assessments; complete requested fields at generation")
    compare = commands.add_parser("compare", help="Compare evaluated runs offline")
    compare.add_argument("--runs", nargs="+", required=True)
    compare.add_argument("--output", required=True)
    compare.add_argument("--hierarchy", action="store_true", help="Require matched trials varying only context_strategy")
    compare.add_argument("--hierarchy-v2", action="store_true", help="Compare section/branch/dual stage ablations")
    args = parser.parse_args()
    for field in ("limit", "max_batches"):
        value = getattr(args, field, None)
        if value is not None and value < 1:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    cfg = load_settings(args.config)
    try:
        if args.command == "doctor":
            doctor(cfg)
        elif args.command == "status":
            index_status(cfg)
        elif args.command == "smoke":
            from retrieval.smoke import live_smoke
            live_smoke(cfg, local_path(args.output))
        elif args.command == "prepare":
            manifest = build_index(cfg, args.lexical_only, args.max_batches)
            print(json.dumps(manifest, ensure_ascii=False, indent=2))
        elif args.command == "run":
            directory = run_questions(cfg, args.split, args.variant, args.output, args.limit, args.resume, args.offset)
            if args.evaluate:
                info = json.loads((directory / "run_info.json").read_text())
                validate_and_evaluate(directory, args.split, info["partial_run"])
        elif args.command == "replay":
            if args.clue_fields:
                if args.answer_only or args.hierarchy:
                    raise ValueError("--clue-fields cannot be combined with other replay modes")
                from retrieval.clue_field_replay import replay_fields
                directory = replay_fields(cfg, local_path(args.source), local_path(args.output))
            else:
                from retrieval.replay import replay_pools
                directory = replay_pools(cfg, local_path(args.source), local_path(args.output), args.answer_only, args.hierarchy)
            if args.evaluate:
                info = json.loads((directory / "run_info.json").read_text())
                validate_and_evaluate(directory, info["split"], info["partial_run"])
        elif args.command == "experiments":
            directories = []
            for variant in ("baseline", "query_only", "feedback"):
                directory = run_questions(cfg, args.split, variant, local_path(args.output) / variant,
                                          args.limit, args.resume)
                directories.append(directory)
                info = json.loads((directory / "run_info.json").read_text())
                validate_and_evaluate(directory, args.split, info["partial_run"])
            from retrieval.compare import compare_runs
            compare_runs(directories, local_path(args.output) / "comparison")
        else:
            from retrieval.compare import compare_runs
            compare_runs([local_path(p) for p in args.runs], local_path(args.output), "v2" if args.hierarchy_v2 else args.hierarchy)
        return 0
    except KeyboardInterrupt:
        print("已中断；已完成结果与索引保留，可以继续运行。", file=sys.stderr)
        return 130
    except Exception as exc:
        print(redact(f"{type(exc).__name__}: {exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

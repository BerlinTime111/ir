"""Offline comparison across evaluated runs (supports both retrieval and agent runs)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ir2026 import read_jsonl
from retrieval.cli import summarize_run
from retrieval.index import save_json


def compare_runs(directories, output):
    runs = []
    for directory in map(Path, directories):
        info = json.loads((directory / "run_info.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        results = read_jsonl(directory / "results.jsonl")
        with (directory / "per_query.csv").open() as stream:
            rows = {r["id"]: r for r in csv.DictReader(stream)}
        runs.append({
            "label": info.get("method") or directory.name,
            "path": str(directory),
            "info": info,
            "metrics": metrics,
            "resources": summarize_run(results),
            "rows": rows,
        })
    first = runs[0]
    for run in runs[1:]:
        if run["info"].get("split") != first["info"].get("split"):
            raise ValueError("Compared runs must use the same split")
        if set(run["rows"]) != set(first["rows"]):
            raise ValueError("Compared runs must contain identical question IDs")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for run in runs:
        m, r = run["metrics"], run["resources"]
        records.append({
            "method": run["label"],
            "method_type": run["info"].get("method_type"),
            "queries": m["queries"],
            "gold_hit_at_1": m["gold_hit_at_1"],
            "gold_hit_at_5": m["gold_hit_at_5"],
            "gold_hit_at_10": m["gold_hit_at_10"],
            "evidence_recall_at_10": m["evidence_recall_at_10"],
            "answer_em": m["answer_em"],
            "mean_tool_calls": m.get("mean_tool_calls", 0.0),
            "mean_elapsed_seconds": r["mean_elapsed_seconds"],
            "p95_elapsed_seconds": r["p95_elapsed_seconds"],
            "total_api_requests": r["total_api_requests"],
            "model_input_tokens": r["model_input_tokens"],
            "model_output_tokens": r["model_output_tokens"],
            "statuses": json.dumps(r["statuses"], ensure_ascii=False),
        })
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    changes = []
    for run in runs[1:]:
        for qid, row in run["rows"].items():
            before = int(first["rows"][qid]["gold_hit_at_10"])
            after = int(row["gold_hit_at_10"])
            changes.append({
                "id": qid,
                "baseline": first["label"],
                "variant": run["label"],
                "before_hit10": before,
                "after_hit10": after,
                "change": "rescued" if after > before else "regressed" if after < before else "unchanged",
                "before_em": int(first["rows"][qid]["answer_em"]),
                "after_em": int(row["answer_em"]),
            })
    if changes:
        with (output / "per_query_changes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(changes[0]))
            writer.writeheader()
            writer.writerows(changes)

    save_json(output / "summary.json", {"runs": records, "changes": changes})
    lines = [
        "# 检索实验对照汇总",
        "",
        "| 方法 | 类型 | 题数 | Hit@1 | Hit@5 | Hit@10 | EvidenceRecall@10 | AnswerEM | 平均工具数 | 平均耗时(s) | API 请求 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rec in records:
        lines.append(
            f"| {rec['method']} | {rec['method_type']} | {rec['queries']} | {rec['gold_hit_at_1']:.3f} | "
            f"{rec['gold_hit_at_5']:.3f} | {rec['gold_hit_at_10']:.3f} | {rec['evidence_recall_at_10']:.3f} | "
            f"{rec['answer_em']:.3f} | {rec['mean_tool_calls']:.2f} | {rec['mean_elapsed_seconds']:.2f} | "
            f"{rec['total_api_requests']} |"
        )
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"对照汇总：{output / 'comparison.md'}")

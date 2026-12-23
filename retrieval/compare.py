"""Offline comparison: reads evaluation artifacts, never participates in retrieval."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ir2026 import read_jsonl
from retrieval.cli import summarize_run
from retrieval.index import save_json


def compare_runs(directories, output, hierarchy_trial=False):
    runs = []
    for directory in map(Path, directories):
        info = json.loads((directory / "run_info.json").read_text())
        metrics = json.loads((directory / "metrics.json").read_text())
        results = read_jsonl(directory / "results.jsonl")
        with (directory / "per_query.csv").open() as stream:
            rows = {r["id"]: r for r in csv.DictReader(stream)}
        runs.append({"path": str(directory), "info": info, "metrics": metrics,
                     "resources": summarize_run(results), "rows": rows})
    first = runs[0]
    for run in runs[1:]:
        if any(bool(run["info"].get(k)) != bool(first["info"].get(k)) for k in ("cached_recall", "cached_rerank")):
            raise ValueError("Cached stage replay and end-to-end runs have different resource scopes")
        if first["info"].get("cached_recall") and run["info"].get("source_run") != first["info"].get("source_run"):
            raise ValueError("Cached comparisons require identical source recall runs")
        fields = ("split", "index_fingerprint") if hierarchy_trial else ("split", "settings_fingerprint", "index_fingerprint")
        for field in fields:
            if run["info"].get(field) != first["info"].get(field):
                raise ValueError(f"Controlled comparison requires matching {field}")
        if hierarchy_trial:
            for item in (first, run):
                if not item["info"].get("hierarchy_trial") or item["info"].get("cached_rerank"):
                    raise ValueError("Hierarchy comparison requires reranked hierarchy trial runs")
            varying = ({"context_strategy", "hierarchy_layout", "hierarchy_dir", "candidate_strategy",
                        "hierarchy_support_strategy", "experiment_label"}
                       if hierarchy_trial == "v2" else {"context_strategy"})
            before = {k: v for k, v in first["info"]["settings"].items() if k not in varying}
            after = {k: v for k, v in run["info"]["settings"].items() if k not in varying}
            same_hierarchy = (run["info"]["hierarchy_manifest"] == first["info"]["hierarchy_manifest"] or
                              hierarchy_trial == "v2" and run["info"]["hierarchy_manifest"]["spec"]["index_fingerprint"] == first["info"]["hierarchy_manifest"]["spec"]["index_fingerprint"])
            if before != after or not same_hierarchy:
                raise ValueError("Hierarchy comparison may vary only context_strategy")
        if set(run["rows"]) != set(first["rows"]):
            raise ValueError("Compared runs must contain identical questions")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    def label(run):
        if hierarchy_trial == "v2":
            return run["info"]["settings"]["experiment_label"]
        return run["info"]["settings"]["context_strategy"] if hierarchy_trial else run["info"]["variant"]
    for run in runs:
        metrics, resources = run["metrics"], run["resources"]
        records.append({"variant": label(run), "queries": metrics["queries"],
                        **{k: metrics[k] for k in ("gold_hit_at_1", "gold_hit_at_5", "gold_hit_at_10",
                                                   "evidence_recall_at_10", "answer_em")},
                        **{k: resources[k] for k in ("mean_elapsed_seconds", "p95_elapsed_seconds", "total_api_requests",
                                                     "model_input_tokens", "model_output_tokens", "estimated_cost_cny")},
                        "statuses": json.dumps(resources["statuses"], ensure_ascii=False)})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    changes = []
    for run in runs[1:]:
        for qid, row in run["rows"].items():
            before = int(first["rows"][qid]["gold_hit_at_10"])
            after = int(row["gold_hit_at_10"])
            changes.append({"id": qid, "baseline": label(first),
                            "variant": label(run), "before_hit10": before, "after_hit10": after,
                            "change": "rescued" if after > before else "regressed" if after < before else "unchanged",
                            "before_seconds": first["rows"][qid]["elapsed_seconds"],
                            "after_seconds": row["elapsed_seconds"]})
    if changes:
        with (output / "per_query_changes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(changes[0]))
            writer.writeheader()
            writer.writerows(changes)
    save_json(output / "summary.json", {"runs": records, "changes": changes,
                                        "partial_run": first["info"].get("partial_run", False)})
    text = ["# 检索实验对照", "", "部分训练/验证题的调试结果不能作为完整验证集结论。" if first["info"].get("partial_run") else "全部问题保留在指标分母中。",
            "", "| 方法 | 题数 | Hit@1 | Hit@5 | Hit@10 | EvidenceRecall@10 | 平均秒数 | API 请求数 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        text.append(f'| {r["variant"]} | {r["queries"]} | {r["gold_hit_at_1"]:.3f} | {r["gold_hit_at_5"]:.3f} | '
                    f'{r["gold_hit_at_10"]:.3f} | {r["evidence_recall_at_10"]:.3f} | {r["mean_elapsed_seconds"]:.2f} | {r["total_api_requests"]} |')
    explanation = ("三组复用同一批L3召回结果；leaf保留叶片段，fixed固定扩展到L2，auto按相邻叶命中及去重覆盖比例向上聚合。其他配置相同。"
                   if hierarchy_trial else "基础版只有一轮检索；query_only 与 feedback 都新增同样数量的查询和一次重排序，区别为是否使用首轮证据。")
    if hierarchy_trial == "v2":
        explanation = "V2阶段对照复用相同召回。leaf_only只保留叶节点，full添加章节上下文并按分支保留支持；no_branch移除分支候选/支持保留，no_sections沿用三叶连续分组。叶候选上限100，父节点最多额外100，实际token需单独比较。"
    elif any(run["info"].get("variant") == "clue_chain" for run in runs):
        explanation = ("两种完整流程使用相同题目、索引和配置。feedback是证据引导补搜；"
                       "clue_chain增加条件拆解、按线索检索、有原文锚点的实体补搜、关系核验和字段化答案。"
                       "两种方法的查询/模型调用数量与阅读范围不同，这是整体方法比较，不是单因素消融。"
                       "与缓存阶段回放的历史成绩不能直接比较端到端耗时和资源。")
    text += ["", explanation,
             "", "费用单价未配置或请求用量不完整时，费用为 null。实际账单还受缓存优惠、免费额度和地区价格影响。",
             "", "逐题变化见 per_query_changes.csv；过程、原文证据和模型输出见各结果目录 traces/。"]
    if first["info"].get("cached_recall"):
        text += ["", "这是缓存候选的阶段回放；时间与资源仅含新执行的候选选择、重排序和答案生成，不含复用的召回/改写。"]
    (output / "comparison.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"对照汇总：{output / 'comparison.md'}")

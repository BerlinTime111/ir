"""Offline analysis of the frozen matched ranker/reader experiment. Reads labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ir2026 import read_jsonl
from retrieval.branch_experiment import VARIANTS
from retrieval.index import save_json
from retrieval.settings import ROOT, fingerprint, public_settings

TITLES = {"global_plain": "原重排＋原阅读", "branch_plain": "分查询重排＋原阅读",
          "global_structured": "原重排＋新阅读", "branch_structured": "分查询重排＋新阅读"}
FACTORS = {"branch_rerank_enabled", "structured_reader_enabled", "experiment_label"}


def read(path):
    return json.loads(path.read_text())


def rank(ids, gold):
    return next((i for i, d in enumerate(dict.fromkeys(ids), 1) if d in gold), None)


def totals(resources):
    keys = ("total_api_requests", "model_input_tokens", "model_output_tokens")
    return {key: sum(r[key] for r in resources) for key in keys}


def analyze(root):
    root = Path(root)
    plan = read(root / "experiment_plan.json")
    if hashlib.sha256((root / "frozen_config.json").read_bytes()).hexdigest() != plan["config_sha256"]:
        raise ValueError("Frozen configuration snapshot changed")
    summaries, details, pairs, costs = [], [], [], {}
    experiments = []
    for split in ("train", "dev"):
        trial = root / f"{split}10"
        exp = read(trial / "experiment.json")
        experiments.append(exp)
        if exp["split"] != split or exp["design"] != {k: list(v) for k, v in VARIANTS.items()}:
            raise ValueError("Unexpected experimental design")
        source = Path(exp["source_run"])
        source_info = read(source / "run_info.json")
        questions = read_jsonl(source / "questions.jsonl")
        ids = [q["id"] for q in questions]
        if ids != exp["query_ids"] or ids != [q["id"] for q in read_jsonl(ROOT / f"datas/{split}.jsonl")[:10]]:
            raise ValueError("Question selection differs from frozen first-ten plan")
        labels = {q["id"]: q for q in read_jsonl(ROOT / f"datas/{split}_labels.jsonl")}
        source_traces = {qid: read_jsonl(source / "traces" / f"{qid}.jsonl") for qid in ids}
        arm_resources = []
        for name, (branch, structured) in VARIANTS.items():
            run = trial / name
            info = read(run / "run_info.json")
            if (info["source_run"] != exp["source_run"] or info["code_fingerprints"] != exp["code_fingerprints"]
                    or info["index_fingerprint"] != source_info["index_fingerprint"]):
                raise ValueError("Unmatched source, code, or index")
            expected = {**exp["settings"], "branch_rerank_enabled": branch,
                        "structured_reader_enabled": structured, "experiment_label": name}
            if info["settings"] != expected:
                raise ValueError("Unexpected arm settings")
            results = read_jsonl(run / "results.jsonl")
            if [r["id"] for r in results] != ids:
                raise ValueError("Incomplete or reordered results")
            with (run / "per_query.csv").open() as f:
                per_query = {r["id"]: r for r in csv.DictReader(f)}
            metrics, resource = read(run / "metrics.json"), read(run / "resource_summary.json")
            arm_resources.append(resource)
            arm_rows = []
            for result in results:
                qid = result["id"]
                trace = read_jsonl(run / "traces" / f"{qid}.jsonl")
                gold = set(labels[qid]["gold_doc_ids"])
                original = source_traces[qid]
                pool = [e for e in original if e["tool"] == "rrf_fusion"][-1]["output"]["hits"]
                cached_pool = [e for e in trace if e["tool"] == "rrf_fusion"]
                selected = [e for e in trace if e["tool"] == "selected_ranking"]
                failed = result["status"] in ("error", "timeout")
                if not failed and (not cached_pool or cached_pool[-1]["output"]["hits"] != pool):
                    raise ValueError("Candidate pool mismatch")
                source_recall = [e["output"] for e in original if e["tool"] in ("bm25_search", "dense_search")]
                cached_recall = [e["output"] for e in trace if e["tool"] in ("bm25_search", "dense_search")]
                if not failed and source_recall != cached_recall:
                    raise ValueError("Cached recall mismatch")
                selected_ids = list(dict.fromkeys(h["doc_id"] for h in selected[-1]["output"]["hits"])) if selected else []
                reads = [e for e in trace if e["tool"] in ("answer_generation", "structured_evidence_read")]
                response = [e for e in trace if e["tool"] in ("answer_generation", "structured_evidence_answer")]
                row = {"split": split, "variant": name, "id": qid,
                       "question": next(q["question"] for q in questions if q["id"] == qid),
                       "gold_answer": labels[qid]["answer"], "answer": result["answer"],
                       "status": result["status"], "answer_em": int(per_query[qid]["answer_em"]),
                       "raw_recall_has_gold": any(gold & set(e["doc_ids"]) for e in original if e["tool"] in ("bm25_search", "dense_search")),
                       "pool_has_gold": any(h["doc_id"] in gold for h in pool),
                       "selected_gold_rank": rank(selected_ids, gold),
                       "pre_reader_hit10": bool(gold & set(selected_ids[:10])),
                       "reader_has_gold": bool(gold & set(reads[-1]["doc_ids"])) if reads else False,
                       "final_gold_rank": rank(result["doc_ids"], gold),
                       "final_hit10": bool(gold & set(result["doc_ids"])),
                       "evidence_recall10": float(per_query[qid]["evidence_recall_at_10"]),
                       "citations": result["evidence"],
                       "model_response": response[-1]["output"].get("model_response") if response else None,
                       "error": result.get("error")}
                arm_rows.append(row)
            details.extend(arm_rows)
            summaries.append({"split": split, "variant": name, "metrics": metrics,
                              "answer_only_resources": resource,
                              "raw_recall_gold_count": sum(r["raw_recall_has_gold"] for r in arm_rows),
                              "pool_gold_count": sum(r["pool_has_gold"] for r in arm_rows),
                              "pre_reader_hit10_count": sum(r["pre_reader_hit10"] for r in arm_rows),
                              "reader_gold_count": sum(r["reader_has_gold"] for r in arm_rows),
                              "nonempty": sum(bool(r["answer"]) for r in arm_rows),
                              "errors": sum(r["status"] in ("error", "timeout") for r in arm_rows)})
        # Validate all three reranks used identical ordered chunk IDs.
        global_rerank_tokens = 0
        for qid in ids:
            shared = read_jsonl(trial / "shared_ranking/traces" / f"{qid}.jsonl")
            ranked = [e for e in shared if e["tool"] in ("rerank", "branch_rerank")]
            if len(ranked) != 3 or any(e["arguments"]["candidate_chunk_ids"] != ranked[0]["arguments"]["candidate_chunk_ids"] for e in ranked):
                raise ValueError("Shared reranks did not use identical pools")
            calls = [e for e in shared if e["tool"] == "api_request"]
            # The first call is the global rerank. Require no retries for this cost allocation.
            if len(calls) != 3 or any(not e["output"]["success"] for e in calls):
                raise ValueError("Cost allocation requires explicit retry handling")
            global_rerank_tokens += calls[0]["output"]["usage"].get("total_tokens", 0)
        shared_resources = read(trial / "shared_ranking/resource_summary.json")
        costs[split] = {"shared_reranking": shared_resources,
                        "actual_factorial_total": totals([shared_resources, *arm_resources]),
                        "fresh_source_total": read(source / "resource_summary.json") if split == "dev" else None,
                        "estimated_isolated_stage_input_tokens": {
                            name: arm_resources[i]["model_input_tokens"] + (shared_resources["model_input_tokens"] if branch else global_rerank_tokens)
                            for i, (name, (branch, _)) in enumerate(VARIANTS.items())}}
        lookup = {(r["variant"], r["id"]): r for r in details if r["split"] == split}
        for old, new, factor in [("global_plain", "branch_plain", "branch/plain"),
                                  ("global_structured", "branch_structured", "branch/structured"),
                                  ("global_plain", "global_structured", "reader/global"),
                                  ("branch_plain", "branch_structured", "reader/branch")]:
            for metric in ("answer_em", "pre_reader_hit10", "final_hit10"):
                wins = [qid for qid in ids if lookup[new, qid][metric] > lookup[old, qid][metric]]
                losses = [qid for qid in ids if lookup[new, qid][metric] < lookup[old, qid][metric]]
                pairs.append({"split": split, "factor": factor, "metric": metric,
                              "wins": wins, "losses": losses, "ties": len(ids) - len(wins) - len(losses)})
    if experiments[0]["settings"] != experiments[1]["settings"] or experiments[0]["code_fingerprints"] != experiments[1]["code_fingerprints"]:
        raise ValueError("Training and validation used different settings/code")
    if experiments[0]["settings"] != public_settings(read(root / "frozen_config.json")):
        raise ValueError("Experiment differs from frozen configuration")
    for name, value in experiments[0]["code_fingerprints"].items():
        if fingerprint((root / "frozen_code" / name).read_text()) != value:
            raise ValueError("Code differs from frozen snapshot")
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    save_json(out / "summary.json", {"plan": plan, "summaries": summaries, "paired_effects": pairs, "costs": costs,
                                    "checks": "Same source/recall/pools within split; same settings/code across splits and frozen snapshot."})
    save_json(out / "diagnostics.json", details)
    keys = [k for k in details[0] if k not in ("model_response", "citations")]
    with (out / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(details)
    lines = ["# 分查询重排与结构化阅读：冻结参数的 2×2 实验", "", "## 设计与解释范围", "",
             "训练集前10题＋预先指定的验证集前10题，每题运行四组，共80份答案。四组共享相同查询、召回和候选池；原题与两条扩展查询各重排一次，再分别调用答案模型。所有推理阶段不读取标签，标签仅用于本离线分析。配置和推理代码在验证前冻结，未根据验证结果调整。",
             "", "分查询重排保留原重排前4篇，再轮流加入扩展分支和原重排的文档。新阅读是一个组件组合：读取前20篇（原版10篇）、原文头部与命中父段、相关目录/作者区域，识别目标类型，按字段回答并引用原文编号。这个实验只能检验阅读组件整体，不能单独把收益归因于提示词或阅读数量。",
             "", "新阅读会把所引用文档移到最终列表前面，因此另列生成前Hit@10。引用格式有效只说明原文位置/字面有效，不证明答案或关系正确。EM是保守归一化精确匹配；语义别名在人工诊断另列，不改官方标签。",
             "", "## 指标", "", "| 分组 | 方法 | 生成前Hit@10 | 最终Hit@1 | 最终Hit@10 | EvidenceRecall@10 | AnswerEM | 非空答案 | 错误 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        m = s["metrics"]
        lines.append(f'| {s["split"]} | {TITLES[s["variant"]]} | {s["pre_reader_hit10_count"]}/10 | {m["gold_hit_at_1"]:.0%} | {m["gold_hit_at_10"]:.0%} | {m["evidence_recall_at_10"]:.4f} | {m["answer_em"]:.0%} | {s["nonempty"]}/10 | {s["errors"]} |')
    lines += ["", "## 配对变化（改善题号／退步题号）", "", "| 分组 | 因素/固定组件 | 指标 | 改善 | 退步 | 持平 |", "|---|---|---|---|---|---:|"]
    for p in pairs:
        lines.append(f'| {p["split"]} | {p["factor"]} | {p["metric"]} | {", ".join(p["wins"]) or "—"} | {", ".join(p["losses"]) or "—"} | {p["ties"]} |')
    lines += ["", "## 阶段覆盖", "", "| 分组 | 方法 | 原召回含gold | 候选池含gold | 阅读文档含gold |", "|---|---|---:|---:|---:|"]
    for s in summaries:
        lines.append(f'| {s["split"]} | {TITLES[s["variant"]]} | {s["raw_recall_gold_count"]}/10 | {s["pool_gold_count"]}/10 | {s["reader_gold_count"]}/10 |')
    lines += ["", "## 资源", "", "以下均是实测API记录。四组使用缓存召回；答案耗时不是完整流程耗时。共享重排只计费/统计一次。单价未配置，不推断人民币金额。", "",
              "| 分组 | 方法 | 答案调用 | 答案输入token | 答案输出token | 答案平均秒 | 独立运行本阶段的估算输入token（重排＋答案） |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s in summaries:
        u = s["answer_only_resources"]
        lines.append(f'| {s["split"]} | {TITLES[s["variant"]]} | {u["total_api_requests"]} | {u["model_input_tokens"]:,} | {u["model_output_tokens"]:,} | {u["mean_elapsed_seconds"]:.2f} | {costs[s["split"]]["estimated_isolated_stage_input_tokens"][s["variant"]]:,} |')
    for split, cost in costs.items():
        lines += ["", f'- {split} 共享重排：{json.dumps(cost["shared_reranking"], ensure_ascii=False)}',
                  f'- {split} 四组试验新增合计（共享重排一次＋四组答案）：{json.dumps(cost["actual_factorial_total"], ensure_ascii=False)}']
    lines += ["", f'验证集另外新跑原流程以构建缓存，其端到端资源另计：{json.dumps(costs["dev"]["fresh_source_total"], ensure_ascii=False)}。训练缓存是历史运行，本轮不重复计入。',
              "", "## 逐题答案", ""]
    def escape(value):
        return str(value or "空").replace("|", "\\|").replace("\n", " ")
    for split in ("train", "dev"):
        lines += [f'### {split}', "", "| ID | 标准答案 | 原重排＋原阅读 | 分查询＋原阅读 | 原重排＋新阅读 | 分查询＋新阅读 |", "|---|---|---|---|---|---|"]
        for row in [r for r in details if r["split"] == split and r["variant"] == "global_plain"]:
            answers = [next(r["answer"] for r in details if r["split"] == split and r["variant"] == name and r["id"] == row["id"]) for name in VARIANTS]
            lines.append("| " + " | ".join(map(escape, [row["id"], row["gold_answer"], *answers])) + " |")
    lines += ["", "## 有效性边界", "", "这是单次生成、每组10题的小样本试验，不代表完整验证集或统计显著提升。普通阅读与新阅读的输入内容、文档数、输出格式和引用选择策略同时改变；分查询因素才是在同一阅读组件下的匹配比较。已有训练题多轮参与开发，其结果仅作诊断。验证题用于本次冻结评估，今后再利用它们调参时，应当视为已见数据。", "",
              "原始结果、逐题trace、评估指标、API用量、冻结代码与配置均保存在本试验目录；diagnostics.json含答案与引用原文，可复查最终判断。"]
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="output/branch_reader_20261018")
    print(analyze(parser.parse_args().root))

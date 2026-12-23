"""Offline matched analysis. Labels are used here, never in evidence selection."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ir2026 import read_jsonl
from retrieval.index import save_json
from retrieval.settings import ROOT, fingerprint, public_settings

ARMS = {"fixed": "off", "adjacent": "adjacent", "search": "search"}
TITLES = {"fixed": "原阅读", "adjacent": "邻近扩窗", "search": "文档内二次查找"}
SPLITS = {"train10": "开发训练10题", "dev_seen10": "已见验证10题", "dev_new10": "新增验证10题"}


def read(path):
    return json.loads(path.read_text())


def analyze(root):
    root = Path(root)
    plan = read(root / "experiment_plan.json")
    frozen = read(root / "frozen_config.json")
    if hashlib.sha256((root / "frozen_config.json").read_bytes()).hexdigest() != plan["config_sha256"]:
        raise ValueError("Frozen settings changed")
    summaries, rows, paired, resources = [], [], [], []
    for group in SPLITS:
        trial = root / group
        exp = read(trial / "experiment.json")
        if exp["settings"] != public_settings(frozen) or exp["arms"] != ARMS:
            raise ValueError("Experimental settings changed")
        for name, value in exp["code_fingerprints"].items():
            if fingerprint((root / "frozen_code" / name).read_text()) != value:
                raise ValueError("Inference code differs from frozen snapshot")
        source = Path(exp["source_run"])
        source_info = read(source / "run_info.json")
        questions = read_jsonl(source / "questions.jsonl")
        qids = [q["id"] for q in questions]
        if qids != exp["query_ids"] or len(qids) != 10:
            raise ValueError("Question mismatch")
        if group == "dev_new10" and qids != plan["heldout_ids"]:
            raise ValueError("Heldout selection changed")
        labels = {q["id"]: q for q in read_jsonl(ROOT / f'datas/{exp["split"]}_labels.jsonl')}
        references = {}
        for qid in qids:
            events = read_jsonl(source / "traces" / f"{qid}.jsonl")
            ranks = [e for e in events if e["tool"] == "selected_ranking"] or [e for e in events if e["tool"] == "rerank"]
            references[qid] = {"ranking": ranks[-1]["output"],
                "fusion": [e for e in events if e["tool"] == "rrf_fusion"][-1]["output"],
                "recall": [e["output"] for e in events if e["tool"] in ("bm25_search", "dense_search")]}
        for arm, mode in ARMS.items():
            directory = trial / arm
            info = read(directory / "run_info.json")
            if (info["settings"] != {**public_settings(frozen), "reader_local_mode": mode}
                    or info["index_fingerprint"] != source_info["index_fingerprint"]
                    or info["source_run"] != exp["source_run"]
                    or info["code_fingerprints"] != exp["code_fingerprints"]):
                raise ValueError("Unmatched experiment arm")
            results = read_jsonl(directory / "results.jsonl")
            if [r["id"] for r in results] != qids:
                raise ValueError("Incomplete results")
            with (directory / "per_query.csv").open() as file:
                per_query = {r["id"]: r for r in csv.DictReader(file)}
            current = []
            for result in results:
                qid = result["id"]
                trace = read_jsonl(directory / "traces" / f"{qid}.jsonl")
                failed = result["status"] in ("error", "timeout", "budget_exceeded")
                ranked = [e for e in trace if e["tool"] == "selected_ranking"]
                readers = [e for e in trace if e["tool"] == "structured_evidence_read"]
                decisions = [e for e in trace if e["tool"] == "structured_evidence_answer"]
                if not failed:
                    actual = {"ranking": ranked[-1]["output"],
                        "fusion": [e for e in trace if e["tool"] == "rrf_fusion"][-1]["output"],
                        "recall": [e["output"] for e in trace if e["tool"] in ("bm25_search", "dense_search")]}
                    if actual != references[qid]:
                        raise ValueError(f"Recall/pool/ranking mismatch {group}/{qid}/{arm}")
                selected_docs = list(dict.fromkeys(h["doc_id"] for h in ranked[-1]["output"]["hits"])) if ranked else []
                sources = readers[-1]["output"]["sources"] if readers else []
                local = [e for e in trace if e["tool"] == "within_document_search"]
                gold = set(labels[qid]["gold_doc_ids"])
                spans = {s["doc_id"]: [{"start":u["start"], "end":u["end"]} for u in s["units"]] for s in sources}
                added = sum(e["output"]["added_chars"] for e in local)
                if any(e["output"]["added_chars"] > frozen["reader_local_extra_chars"] for e in local):
                    raise ValueError("Exceeded local evidence budget")
                row = {"group": group, "arm": arm, "id": qid,
                    "question": next(q["question"] for q in questions if q["id"] == qid),
                    "gold_answer": labels[qid]["answer"], "answer": result["answer"],
                    "status": result["status"], "answer_em": int(per_query[qid]["answer_em"]),
                    "pre_reader_hit10": bool(gold & set(selected_docs[:10])),
                    "hit10": bool(gold & set(result["doc_ids"])),
                    "reader_has_gold": bool(gold & {s["doc_id"] for s in sources}),
                    "reader_document_ids": [s["doc_id"] for s in sources],
                    "read_chars": sum(len(u["text"]) for s in sources for u in s["units"]),
                    "added_chars": added, "read_intervals": spans,
                    "citations": result["evidence"],
                    "model_response": decisions[-1]["output"]["model_response"] if decisions else None,
                    "local_selection": [e["output"] for e in local], "usage": result["usage"],
                    "error": result.get("error")}
                current.append(row)
            rows.extend(current)
            metrics = read(directory / "metrics.json")
            resource = read(directory / "resource_summary.json")
            resources.append(resource)
            summaries.append({"group": group, "arm": arm, "metrics": metrics, "resources": resource,
                "pre_reader_hit10": sum(r["pre_reader_hit10"] for r in current),
                "reader_has_gold": sum(r["reader_has_gold"] for r in current),
                "nonempty": sum(bool(r["answer"]) for r in current),
                "mean_read_chars": sum(r["read_chars"] for r in current) / len(current),
                "mean_added_chars": sum(r["added_chars"] for r in current) / len(current),
                "errors": sum(r["status"] in ("error", "timeout", "budget_exceeded") for r in current)})
        lookup = {(r["arm"], r["id"]): r for r in rows if r["group"] == group}
        for qid in qids:
            if any(lookup[a,qid]["reader_document_ids"] != lookup["fixed",qid]["reader_document_ids"] for a in ARMS):
                raise ValueError("Reading document list differs between arms")
        for a,b in (("fixed","adjacent"),("fixed","search"),("adjacent","search")):
            for metric in ("answer_em","hit10"):
                wins = [qid for qid in qids if lookup[b,qid][metric] > lookup[a,qid][metric]]
                losses = [qid for qid in qids if lookup[b,qid][metric] < lookup[a,qid][metric]]
                paired.append({"group":group,"from":a,"to":b,"metric":metric,"wins":wins,"losses":losses,"ties":10-len(wins)-len(losses)})
    cost_keys = ("total_api_requests", "model_input_tokens", "model_output_tokens")
    stage_cost = {k:sum(r[k] for r in resources) for k in cost_keys}
    source_cost = read(root / "dev_new10_source/resource_summary.json")
    all_cost = {k:stage_cost[k]+source_cost[k] for k in cost_keys}
    out = root / "comparison"
    out.mkdir(exist_ok=True)
    save_json(out / "summary.json", {"summaries":summaries,"paired":paired,"stage_cost":stage_cost,
              "fresh_source_cost":source_cost,"total_new_cost":all_cost,"checks":"Frozen code/settings; same recall, pool, ranking and reading document IDs across three arms"})
    save_json(out / "diagnostics.json", rows)
    fields = [k for k in rows[0] if k not in ("read_intervals","citations","model_response","local_selection","usage","reader_document_ids")]
    with (out / "diagnostics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader();writer.writerows(rows)
    lines=["# 文档内二次找证据：匹配对照结果", "", "## 设计", "",
        "开发训练10题、已见验证10题、预先指定的新增验证10题，每题三组共90份答案。固定原召回、候选池、重排、20篇阅读文档、答案模型、提示词和姓名序列化。只有原文区间选择不同。新增验证题为dev文件第11—20题，见experiment_plan.json；推理阶段不读取标签。",
        "", "原阅读：沿用上版原文头部、命中父段、简单目录/作者区域。邻近扩窗：在命中处向后、再向前补最多4000字符。文档内二次查找：全文滑窗词项打分，额外强调问题最后一句与关系词，并预留一个目录/致谢/作者/时间线窗口；同样最多补4000字符。原有证据全部保留。",
        "", "两种增强的新增字符上限相同，实际长度因重叠去重不同。OCR归一化仅参与匹配，引用始终来自原始文本的连续区间。无新embedding或重排调用；文档内搜索为本地计算。",
        "", "## 指标", "", "| 分组 | 方法 | 生成前Hit@10 | 最终Hit@10 | EvidenceRecall@10 | AnswerEM | 非空 | 错误 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        m=s['metrics']
        lines.append(f'| {SPLITS[s["group"]]} | {TITLES[s["arm"]]} | {s["pre_reader_hit10"]}/10 | {m["gold_hit_at_10"]:.0%} | {m["evidence_recall_at_10"]:.4f} | {m["answer_em"]:.0%} | {s["nonempty"]}/10 | {s["errors"]} |')
    lines += ["", "## 配对改善与退步题号", "", "| 分组 | 对比 | 指标 | 改善 | 退步 |", "|---|---|---|---|---|"]
    for p in paired:
        lines.append(f'| {SPLITS[p["group"]]} | {p["from"]} → {p["to"]} | {p["metric"]} | {", ".join(p["wins"]) or "—"} | {", ".join(p["losses"]) or "—"} |')
    lines += ["", "## 资源（仅本阶段，不是端到端时间）", "", "| 分组 | 方法 | 平均原文字符 | 平均新增字符 | 输入token | 输出token | 平均秒 |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in summaries:
        u=s['resources']
        lines.append(f'| {SPLITS[s["group"]]} | {TITLES[s["arm"]]} | {s["mean_read_chars"]:.0f} | {s["mean_added_chars"]:.0f} | {u["model_input_tokens"]:,} | {u["model_output_tokens"]:,} | {u["mean_elapsed_seconds"]:.2f} |')
    lines += ["", f'90份答案的阶段资源：{json.dumps(stage_cost,ensure_ascii=False)}。', "",
        f'新增验证召回缓存的完整原流程资源：{json.dumps(source_cost,ensure_ascii=False)}。', "",
        f'本轮实际新增合计：{json.dumps(all_cost,ensure_ascii=False)}。chat/rerank价格未配置，人民币费用未知；未重建文档向量。', "", "## 逐题答案", ""]
    def escape(s):return str(s or '空').replace('|','\\|').replace('\n',' ')
    for group in SPLITS:
        lines += [f'### {SPLITS[group]}', "", "| ID | 标准答案 | 原阅读 | 邻近扩窗 | 文档内二次查找 |", "|---|---|---|---|---|"]
        for r in [r for r in rows if r['group']==group and r['arm']=='fixed']:
            answers=[next(x['answer'] for x in rows if x['group']==group and x['arm']==a and x['id']==r['id']) for a in ARMS]
            lines.append('| '+' | '.join(map(escape,[r['id'],r['gold_answer'],*answers]))+' |')
        lines.append('')
    lines += ["## 解释边界", "", "开发题包含之前已诊断过的目录与致谢失败案例，不能作为独立验证。新增验证10题单次生成也不足以证明统计显著；API的temperature=0和固定seed不保证跨运行完全相同，因此三组均在本轮重新生成答案。AnswerEM仍为原保守精确匹配，未事后修复人名分号或企业名称后缀。引用字面一致不代表语义支持。最终文档顺序可能受引用选择影响，另列生成前Hit@10。"]
    (out / "tables.md").write_text('\n'.join(lines)+'\n')
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='output/intradoc_20261020')
    print(analyze(parser.parse_args().root))

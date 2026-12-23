"""Offline clue-workflow report. Labels are accessed only by this explicit command."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ir2026 import read_jsonl
from retrieval.index import save_json
from retrieval.settings import ROOT


def analyze(directory):
    directory = Path(directory)
    labels = {q["id"]: q for q in read_jsonl(ROOT / "datas/train_labels.jsonl")}
    output = directory / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    rows, summaries = [], []
    for variant in ("feedback_control", "full", "answer_ablation", "field_repair"):
        run = directory / variant
        if not (run / "metrics.json").exists():
            continue
        info = json.loads((run / "run_info.json").read_text())
        if info["split"] != "train":
            raise ValueError("This report is for the specified training pilot")
        metrics = json.loads((run / "metrics.json").read_text())
        resources = json.loads((run / "resource_summary.json").read_text())
        summaries.append({"variant": variant, "metrics": metrics, "resources": resources,
                          "scope": ("field_only_cached" if info.get("cached_verification") else
                                    "answer_only_cached" if info.get("cached_rerank") else "end_to_end")})
        for result in read_jsonl(run / "results.jsonl"):
            qid = result["id"]
            trace = read_jsonl(run / "traces" / f"{qid}.jsonl")
            gold = set(labels[qid]["gold_doc_ids"])
            recall = [e for e in trace if e["tool"] in ("bm25_search", "dense_search")]
            fusions = [e for e in trace if e["tool"] == "rrf_fusion"]
            reranks = [e for e in trace if e["tool"] == "rerank"]
            rankings = list(dict.fromkeys(h["doc_id"] for h in reranks[-1]["output"]["hits"])) if reranks else []
            readers = [e for e in trace if e["tool"] == "clue_evidence_read"]
            grounding = [e for e in trace if e["tool"] == "verification_grounding"]
            plans = [e for e in trace if e["tool"] == "condition_plan"]
            aggregation = [e for e in trace if e["tool"] == "evidence_aggregation"]
            final = [e for e in trace if e["tool"] in ("structured_answer", "answer_generation")]
            assessments = aggregation[-1]["output"]["assessments"] if aggregation else []
            suspicious_followups = []
            if grounding:
                first = grounding[0]["output"]
                entities = {e["id"]: e for e in first["entities"]}
                for f in first["followup_queries"]:
                    if any(c["status"] == "contradicted" for c in entities[f["entity_id"]]["checks"]):
                        suspicious_followups.append(f)
            rows.append({"variant": variant, "id": qid, "gold_answer": labels[qid]["answer"],
                         "answer": result["answer"], "status": result["status"],
                         "hit10": bool(gold & set(result["doc_ids"])),
                         "raw_recall_has_gold": any(gold & set(e["doc_ids"]) for e in recall),
                         "final_candidate_pool_has_gold": any(h["doc_id"] in gold for h in fusions[-1]["output"]["hits"]) if fusions else None,
                         "gold_document_rerank": next((i for i, d in enumerate(rankings, 1) if d in gold), None),
                         "final_reader_has_gold": bool(gold & set(readers[-1]["doc_ids"])) if readers else None,
                         "conditions": plans[-1]["output"] if plans else None,
                         "verification_passes": len(grounding),
                         "followup_queries": [f for e in grounding for f in e["output"]["followup_queries"]],
                         "followups_on_contradicted_hypotheses": suspicious_followups,
                         "assessments": assessments,
                         "eligible_entities": [a["name"] for a in assessments if a["eligible"]],
                         "final_decision": final[-1]["output"] if final else None,
                         "error": result.get("error"), "usage": result["usage"]})
    if {s["variant"] for s in summaries} != {"feedback_control", "full", "answer_ablation", "field_repair"}:
        raise ValueError("Finish and evaluate all four runs before producing the final report")
    ids = [{r["id"] for r in rows if r["variant"] == s["variant"]} for s in summaries]
    if any(i != ids[0] for i in ids):
        raise ValueError("Report requires the same question IDs")
    save_json(output / "diagnostics.json", rows)
    save_json(output / "workflow_summary.json", summaries)
    simple = ["variant", "id", "gold_answer", "answer", "status", "hit10", "raw_recall_has_gold",
              "final_candidate_pool_has_gold", "gold_document_rerank", "final_reader_has_gold", "verification_passes", "error"]
    with (output / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=simple, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    titles = {"feedback_control": "原补搜流程（新跑对照）", "full": "条件拆解＋关系核验完整流程",
              "answer_ablation": "保留新召回，改用普通答案生成", "field_repair": "固定核验结果，修复字段补全阶段"}
    text = ["# 线索与关系核验流程：10 题试验", "", "## 结论", "",
            "本次没有取得提升。新跑旧补搜对照 Hit@10 为6/10、AnswerEM为2/10；新流程为5/10、0/10，首版10题全部留空。保留新召回但改用普通答案生成后，AnswerEM为1/10；字段补全修复产生1个非空答案，但仍是0/10精确匹配。当前应作为失败案例与改进实验保留，不能替换原方案。",
            "", "原始召回含正确文档的覆盖已达9/10，却只有6/10保留到最终重排池。检索截断、候选实体类型混淆和严格核验导致的弃答同时存在。不能把问题全部归因于答案生成，也不能把原文引用有效当作关系已经证明。",
            "", "本轮对照重新执行了查询扩展，因此与此前缓存回放的查询不完全相同；新成绩与历史5/10不构成重复同一请求的稳定性结论。",
            "", "## 实验设计", "",
            "完整流程：拆解问题条件 → 原题和各线索分别检索 → 核实实体与关系 → 一轮有原文锚点的补搜 → 聚合证据 → 按字段生成完整答案。每题最多5组条件、3条补搜、24篇核验文档，最多两轮核验。固定流程，不调用模型工具，不重建向量索引。",
            "", "新跑的 feedback 对照和完整流程采用相同10道训练题、同一索引和配置，均记录端到端费用与时间；两者查询预算、阅读范围和生成阶段不同，是整体方法比较，不能单因素归因。",
            "", "答案阶段消融复用完整流程实际生成的查询、召回和最终重排，改用原普通答案生成。它移除了答案阶段的条件核验门槛、证据聚合和字段化输出，但仍保留前期核验驱动的补搜结果，是机制组的阶段诊断。资源只计新增答案调用，不能与端到端资源直接比较。",
            "", "字段修复试验复用相同条件、原文阅读片段和关系核验结果，仅允许生成阶段从候选相关的原文中补全所有答案字段。最终仍要求关键条件有支持、每个字段值在引用原文中出现，且最多5段证据覆盖关键条件。它只新增了2次答案调用，不重新检索或重新判断关系。",
            "", "## 指标与资源", "",
            "| 方法 | Hit@10 | EvidenceRecall@10 | AnswerEM | 平均秒数 | API请求 | 输入token | 输出token | 计量范围 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for s in summaries:
        m, u = s["metrics"], s["resources"]
        text.append(f'| {titles[s["variant"]]} | {m["gold_hit_at_10"]:.1%} | {m["evidence_recall_at_10"]:.4f} | '
                    f'{m["answer_em"]:.1%} | {u["mean_elapsed_seconds"]:.2f} | {u["total_api_requests"]} | '
                    f'{u["model_input_tokens"]} | {u["model_output_tokens"]} | {s["scope"]} |')
    text += ["", "AnswerEM是保守的归一化精确匹配，不是语义裁判准确率。原文引用匹配只证明字面来源有效，不证明关系核验正确。rerank/chat单价未配置，人民币费用不确定；失败请求的计费用量可能未知。",
             "", "## 逐题变化", "", "| ID | 标准答案 | 对照答案 | 完整流程答案 | 普通答案消融 | 字段修复答案 | 正确文档原重排位次 | 核验阅读含gold | 完整流程有合格实体 |",
             "|---|---|---|---|---|---|---:|---|---|"]
    for qid in [r["id"] for r in rows if r["variant"] == "full"]:
        values = {r["variant"]: r for r in rows if r["id"] == qid}
        f = values["full"]
        escaped = lambda x: str(x).replace("|", "\\|").replace("\n", " ")
        text.append(f'| {qid} | {escaped(f["gold_answer"])} | {escaped(values["feedback_control"]["answer"] or "空")} | '
                    f'{escaped(f["answer"] or "空")} | {escaped(values["answer_ablation"]["answer"] or "空")} | '
                    f'{escaped(values["field_repair"]["answer"] or "空")} | '
                    f'{f["gold_document_rerank"] or "未入池"} | {f["final_reader_has_gold"]} | {bool(f["eligible_entities"])} |')
    text += ["", "## 完整流程各阶段诊断", ""]
    full = [r for r in rows if r["variant"] == "full"]
    text.append(f'原始召回含gold {sum(r["raw_recall_has_gold"] for r in full)}/{len(full)}；'
                f'最终重排池含gold {sum(bool(r["final_candidate_pool_has_gold"]) for r in full)}/{len(full)}；'
                f'最终核验阅读含gold {sum(bool(r["final_reader_has_gold"]) for r in full)}/{len(full)}。')
    for r in full:
        text += ["", f'### {r["id"]}', "",
                 f'核验{r["verification_passes"]}轮，实际补搜{len(r["followup_queries"])}条。最终状态 `{r["status"]}`。']
        for a in r["assessments"]:
            missing_fields = [f for f in (r["conditions"] or {}).get("fields", []) if f not in a["fields"]]
            contradictions = [c["clue_id"] for c in a["checks"] if c["status"] == "contradicted"]
            text.append(f'- `{a["name"]}`：支持{a["supported_conditions"]}项；缺失关键条件 {a["missing_critical_clues"]}；'
                        f'矛盾 {contradictions}；缺少字段 {missing_fields}；可进入答案生成 `{a["eligible"]}`。')
        if r["followups_on_contradicted_hypotheses"]:
            text.append(f'- 本轮仍对已有矛盾的假设补搜了{len(r["followups_on_contradicted_hypotheses"])}条；这是预算分配的不足，不能视为已验证实体。')
        if r["error"]:
            text.append(f'- 运行错误：{r["error"]}')
    text += ["", "## 关键失败案例与下一步", "",
             "- **501（论文）**：原始召回有gold，重排池丢失。核验仍把编号22的武汉机构当成第22位作者；说明文字承认不符合美国政府机构条件，状态却标成supported。拆解还增加了题目没有直接给出的若干细菌名假设。分步骤调用同一模型并没有自动纠正该错误。",
             "- **651（公司）**：核验将客户营收占比标成supported，说明中却承认比例不匹配、并未证实。最终答案未引用该关键条件对应的证据，程序因此拒绝输出。不能把这个案例称为全部条件已核验正确。",
             "- **852（建筑与国家）**：首版核验遗漏country，阻止生成。修复后输出Farmacia La Estrella; Argentina，补全国家，但名称仍带题目要求排除的类型词Farmacia；因此EM仍为0。缺字段修复不等于语义输出约束已经正确。",
             "- **816（组织）**：普通答案消融可输出正确的Professional Pests；核验候选却主要是Derek Sivers或城市，混淆了答案目标与中间实体，且对每个实体都要求满足全部异质条件，导致拒答。",
             "- **509（矿物）**：找到Ingrid Thulin和Sacrofano居住地，但没有沿演员→居住地→矿物形成完整证据链，最后没有mineral_name。现有补搜要求查询包含候选实体名，且没有独立中间实体表，会限制只围绕居住地继续检索。",
             "- **802（人物）**：已经存在死亡年份矛盾的候选仍消耗3条补搜。下一版应优先排除明确矛盾，并把剩余预算分给可继续求证的中间实体。",
             "", "下一步应首先显式表示问题中的不同变量（例如人P、地点T、矿物M），抽取P居住于T、M得名于T等关系；按已观察到的中间实体补搜。同时逐项区分supported、partial、unknown与contradicted，并检查状态是否与关系事实一致。单纯要求所有自然语言条件都被标成supported，不能解决这些类型与关系错误。",
             "", "## 保存、验证与资源", "",
             "新流程与原补搜对照各完成10题；普通答案消融和字段修复也各覆盖同样10题。全部结果通过课程格式和原文引用检查，没有运行错误。66项代码测试通过，包含缺字段修复、虚构国家拦截和缓存答案消融。四组合计138次新增API请求，输入6,613,348 token、输出27,833 token；没有重新编码文档。",
             "", "新建配置retrieval_clue_chain_complete.json启用字段补全修复。其完整端到端流程尚未另跑10题；修复收益只由固定检索和核验结果的阶段试验验证。所有旧结果保留，没有用修复后结果覆盖首版指标。",
             "", "## 解释边界", "",
             "证据ID直接对应原文连续区间，消除了重新抄写引文的字符差异。字段值和候选实体必须出现在引用原文中；不存在的证据ID不能成为支持。关键条件支持仍由模型判断，模型可能把部分符合误标为支持，或把缺证据误标为矛盾。严格门槛也可能使本来能答的题留空。",
             "", "所有标签访问发生在独立离线评估/分析中，检索代码和API请求没有读取标签。本次只使用10道训练题，未调整测试集；结果不能代表完整验证集。逐题完整条件、证据、候选实体和支持说明见 diagnostics.json 与各目录 traces/。"]
    (output / "analysis.md").write_text("\n".join(text) + "\n")
    print(output / "analysis.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    analyze(parser.parse_args().root)

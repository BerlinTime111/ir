"""Offline analysis of target-relation and requested-field factor trials."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from ir2026 import read_jsonl
from retrieval.index import save_json
from retrieval.settings import ROOT, fingerprint, public_settings
from retrieval.target_experiment import ARMS

GROUPS={'train_cases5':'已见训练案例5题','dev_cases5':'已见验证案例5题','heldout10':'新增验证10题'}
TITLES={'adjacent_original':'扩窗＋原回答','target_original':'目标取证＋原回答',
        'adjacent_contract':'扩窗＋字段约束','target_contract':'目标取证＋字段约束'}


def read(path):return json.loads(path.read_text())


def add(values):
    return None if any(x is None for x in values) else sum(values)


def measured(directory, planning=False):
    resource=read(directory/'resource_summary.json')
    records=read_jsonl(directory/('plans.jsonl' if planning else 'results.jsonl'))
    usages=[v for r in records for v in r['usage'].get('api_usage',{}).values()]
    resource['known_input_tokens']=sum(v.get('known_input_tokens',0) for v in usages)
    resource['known_output_tokens']=sum(v.get('known_output_tokens',0) for v in usages)
    return resource


def number(value):return '未知' if value is None else f'{value:,}'


def analyze(root):
    root=Path(root);plan=read(root/'experiment_plan.json');frozen=read(root/'frozen_config.json')
    if hashlib.sha256((root/'frozen_config.json').read_bytes()).hexdigest()!=plan['config_sha256']:
        raise ValueError('Frozen configuration changed')
    rows=[];summaries=[];pairs=[];costs={};resources=[]
    for group in GROUPS:
        trial=root/group;exp=read(trial/'experiment.json');source=Path(exp['source_run'])
        old=read(source/'run_info.json');qs=read_jsonl(source/'questions.jsonl');qids=[q['id'] for q in qs]
        if qids!=plan['groups'][group] or qids!=exp['query_ids'] or exp['settings']!=public_settings(frozen):
            raise ValueError('Question/configuration selection changed')
        if exp['arms']!={k:list(v) for k,v in ARMS.items()}:
            raise ValueError('Experimental design changed')
        for file,h in exp['code_fingerprints'].items():
            if fingerprint((root/'frozen_code'/file).read_text())!=h:
                raise ValueError('Code differs from frozen snapshot')
        labels={r['id']:r for r in read_jsonl(ROOT/f'datas/{old["split"]}_labels.jsonl')}
        plans={r['id']:r for r in read_jsonl(trial/'shared_plan/plans.jsonl')}
        if list(plans)!=qids:raise ValueError('Incomplete shared planning records')
        canonical={};readers={}
        for qid in qids:
            es=read_jsonl(source/'traces'/f'{qid}.jsonl')
            ranks=[e for e in es if e['tool']=='selected_ranking'] or [e for e in es if e['tool']=='rerank']
            canonical[qid]={'ranking':ranks[-1]['output'],'pool':[e for e in es if e['tool']=='rrf_fusion'][-1]['output'],
                'recall':[e['output'] for e in es if e['tool'] in ('bm25_search','dense_search')]}
        group_resources={}
        for arm,(mode,contract) in ARMS.items():
            d=trial/arm;info=read(d/'run_info.json')
            expected={**public_settings(frozen),'reader_local_mode':mode,'reader_target_schema_enabled':contract}
            if (info['settings']!=expected or info['index_fingerprint']!=old['index_fingerprint']
                    or info['source_run']!=exp['source_run'] or info['code_fingerprints']!=exp['code_fingerprints']):
                raise ValueError('Arm metadata mismatch')
            results=read_jsonl(d/'results.jsonl')
            if [r['id'] for r in results]!=qids:raise ValueError('Incomplete arm')
            with (d/'per_query.csv').open() as f:metrics_by_id={r['id']:r for r in csv.DictReader(f)}
            current=[]
            for result in results:
                qid=result['id'];events=read_jsonl(d/'traces'/f'{qid}.jsonl')
                failed=result['status'] in ('error','timeout','budget_exceeded')
                ranks=[e for e in events if e['tool']=='selected_ranking']
                reads=[e for e in events if e['tool']=='structured_evidence_read']
                decisions=[e for e in events if e['tool']=='structured_evidence_answer']
                if not failed:
                    actual={'ranking':ranks[-1]['output'],'pool':[e for e in events if e['tool']=='rrf_fusion'][-1]['output'],
                        'recall':[e['output'] for e in events if e['tool'] in ('bm25_search','dense_search')]}
                    if actual!=canonical[qid]:raise ValueError('Unmatched recall/ranking/pool')
                sources=reads[-1]['output']['sources'] if reads else []
                readers[arm,qid]=sources if not failed else None
                if not failed and (mode=='target' or contract):
                    ep=[e for e in events if e['tool']=='answer_target_plan'][-1]['output']
                    if ep!=plans[qid]['plan']:raise ValueError('Shared plan mismatch')
                if reads:
                    request_contract=reads[-1]['output'].get('answer_contract')
                    if request_contract!=(plans[qid]['plan'] if contract else None):
                        raise ValueError('Unexpected contract in answer prompt')
                ranked_docs=list(dict.fromkeys(h['doc_id'] for h in ranks[-1]['output']['hits'])) if ranks else []
                gold=set(labels[qid]['gold_doc_ids'])
                local=[e['output'] for e in events if e['tool']=='within_document_search']
                if any(e['added_chars']>frozen['reader_local_extra_chars'] for e in local):
                    raise ValueError('Evidence budget exceeded')
                row={'group':group,'arm':arm,'id':qid,'gold_answer':labels[qid]['answer'],
                    'question':next(q['question'] for q in qs if q['id']==qid),
                    'answer':result['answer'],'status':result['status'],'answer_em':int(metrics_by_id[qid]['answer_em']),
                    'pre_hit10':bool(gold&set(ranked_docs[:10])),'hit10':bool(gold&set(result['doc_ids'])),
                    'raw_recall_has_gold':any(h['doc_id'] in gold for e in canonical[qid]['recall'] for h in e['hits']),
                    'pool_has_gold':any(h['doc_id'] in gold for h in canonical[qid]['pool']['hits']),
                    'reader_has_gold':bool(gold&{s['doc_id'] for s in sources}),
                    'read_chars':sum(len(u['text']) for s in sources for u in s['units']),
                    'added_chars':sum(e['added_chars'] for e in local),
                    'plan':plans[qid]['plan'],'plan_error':plans[qid]['error'],
                    'model_response':decisions[-1]['output']['model_response'] if decisions else None,
                    'accepted':decisions[-1]['output']['accepted'] if decisions else False,
                    'citations':result['evidence'],'local_selection':local,'error':result.get('error')}
                current.append(row)
            rows.extend(current)
            m=read(d/'metrics.json');u=measured(d);group_resources[arm]=u;resources.append(u)
            summaries.append({'group':group,'arm':arm,'n':len(qids),'metrics':m,'answer_only_resources':u,
                'nonempty':sum(bool(r['answer']) for r in current),'pre_hit10':sum(r['pre_hit10'] for r in current),
                'raw_recall_gold':sum(r['raw_recall_has_gold'] for r in current),
                'pool_gold':sum(r['pool_has_gold'] for r in current),
                'reader_gold':sum(r['reader_has_gold'] for r in current),
                'errors':sum(r['status'] in ('error','timeout','budget_exceeded') for r in current),
                'mean_read_chars':sum(r['read_chars'] for r in current)/len(qids)})
        for qid in qids:
            for a,b in (('adjacent_original','adjacent_contract'),('target_original','target_contract')):
                if readers[a,qid] is not None and readers[b,qid] is not None and readers[a,qid]!=readers[b,qid]:
                    raise ValueError('Contract arms received different evidence')
            valid=[s for (a,q),s in readers.items() if q==qid and s is not None]
            if any([r['doc_id'] for r in s]!=[r['doc_id'] for r in valid[0]] for s in valid):
                raise ValueError('Reading document selection changed')
        lookup={(r['arm'],r['id']):r for r in rows if r['group']==group}
        for a,b,factor in [('adjacent_original','target_original','A/原回答'),('adjacent_contract','target_contract','A/字段约束'),
                           ('adjacent_original','adjacent_contract','B/扩窗'),('target_original','target_contract','B/目标取证')]:
            for metric in ('answer_em','hit10'):
                wins=[qid for qid in qids if lookup[b,qid][metric]>lookup[a,qid][metric]]
                losses=[qid for qid in qids if lookup[b,qid][metric]<lookup[a,qid][metric]]
                pairs.append({'group':group,'factor':factor,'metric':metric,'wins':wins,'losses':losses,'ties':len(qids)-len(wins)-len(losses)})
        shared=measured(trial/'shared_plan',True);resources.append(shared)
        costs[group]={'shared_plan':shared,'isolated_stage_input_tokens':{
            a:add([u['model_input_tokens'],0 if a=='adjacent_original' else shared['model_input_tokens']]) for a,u in group_resources.items()}}
    keys=('total_api_requests','model_input_tokens','model_output_tokens','known_input_tokens','known_output_tokens')
    stage={k:add([r[k] for r in resources]) for k in keys}
    source_cost=measured(root/'heldout10_source')
    prior_stage={k:0 for k in keys}
    prior_statuses={}
    if plan.get('prior_attempt_root'):
        prior=Path(plan['prior_attempt_root'])
        for group in GROUPS:
            for name in [*ARMS,'shared_plan']:
                u=measured(prior/group/name,name=='shared_plan')
                if u['queries']!=len(plan['groups'][group]):raise ValueError('Prior attempt not complete')
                prior_statuses[group+'/'+name]=u['statuses']
                for k in keys:prior_stage[k]=add([prior_stage[k],u[k]])
    total={k:add([stage[k],source_cost[k],prior_stage[k]]) for k in keys}
    out=root/'comparison';out.mkdir(exist_ok=True)
    save_json(out/'summary.json',{'summaries':summaries,'paired_effects':pairs,'costs':costs,
        'actual_stage_resources':stage,'fresh_source_resources':source_cost,'prior_attempt_stage_resources':prior_stage,
        'prior_attempt_statuses':prior_statuses,'total_new_resources':total,'plan':plan,
        'checks':'Frozen code/config; fixed recall/pools/rankings/documents; identical source text across B arms; shared question-only plan'})
    save_json(out/'diagnostics.json',rows)
    fields=[k for k in rows[0] if k not in ('plan','model_response','citations','local_selection')]
    with (out/'diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['# 目标关系取证与答案字段约束：2×2实验','',
        '10道已见案例是有目的选出的机制诊断样本，不作为无偏效果估计。新增验证题为dev第21—30题，预先按文件顺序选定。首版推理前冻结代码和参数。四组固定召回、候选池、排名和20篇阅读文档，每篇保留旧证据并最多新增4000字符。','',
        ('本修复版只调整辅助关系短语的输入校验：非题目原文的可选短语被丢弃，不再导致整题失败；目标句仍须逐字匹配。该修复发生在首版验证运行中发现校验失败后，未查看验证标准答案或调整检索/生成参数。首版完整保留，本版全部重新运行，未挑选两版较好的答案。' if plan.get('prior_attempt_root') else '本版参数和代码在验证前冻结。'),'',
        'A：在全文中按所求关系和目标章节取证，对照为邻近扩窗。B：将问题指定的输出字段作为生成约束，检查字段名和顺序，并要求姓名/日期是完整单字段；对照为原结构化回答。B包括目标提示、字段约束与输出规范，不是只改标点。规划只读取问题，不读取文档或答案标签。','',
        '每题的规划调用共享一次。原对照不使用规划；其余组使用相同规划。重排和召回均缓存，表中耗时不是端到端耗时。','',
        '## 指标','', '| 分组 | 方法 | 生成前Hit@10 | 最终Hit@10 | EvidenceRecall@10 | AnswerEM | 非空 | 错误 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        m=s['metrics'];n=s['n']
        lines.append(f'| {GROUPS[s["group"]]} | {TITLES[s["arm"]]} | {s["pre_hit10"]}/{n} | {m["gold_hit_at_10"]:.0%} | {m["evidence_recall_at_10"]:.4f} | {m["answer_em"]:.0%} | {s["nonempty"]}/{n} | {s["errors"]} |')
    lines+=['','## 配对消融','', '| 分组 | 因素/固定组件 | 指标 | 改善题号 | 退步题号 |', '|---|---|---|---|---|']
    for p in pairs:lines.append(f'| {GROUPS[p["group"]]} | {p["factor"]} | {p["metric"]} | {", ".join(p["wins"]) or "—"} | {", ".join(p["losses"]) or "—"} |')
    lines+=['','## 阶段覆盖（原扩窗对照，离线标签诊断）','', '| 分组 | 原召回含gold | 候选池含gold | 阅读文档含gold |', '|---|---:|---:|---:|']
    for s in [s for s in summaries if s['arm']=='adjacent_original']:
        lines.append(f'| {GROUPS[s["group"]]} | {s["raw_recall_gold"]}/{s["n"]} | {s["pool_gold"]}/{s["n"]} | {s["reader_gold"]}/{s["n"]} |')
    lines+=['','## 资源（阅读/答案阶段）','', '| 分组 | 方法 | 平均原文字符 | 答案输入token | 输出token | 平均秒 | 单独运行本阶段输入token（含必要规划） |', '|---|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        u=s['answer_only_resources']
        lines.append(f'| {GROUPS[s["group"]]} | {TITLES[s["arm"]]} | {s["mean_read_chars"]:.0f} | {number(u["model_input_tokens"])} | {number(u["model_output_tokens"])} | {u["mean_elapsed_seconds"]:.2f} | {number(costs[s["group"]]["isolated_stage_input_tokens"][s["arm"]])} |')
    lines+=['',f'各批共享规划资源：{json.dumps({g:v["shared_plan"] for g,v in costs.items()},ensure_ascii=False)}','',
        f'四组答案＋共享规划一次的实际阶段资源：{json.dumps(stage,ensure_ascii=False)}','',
        f'新增验证召回缓存单列：{json.dumps(source_cost,ensure_ascii=False)}','',
        f'首版尝试阶段消耗（修复版另列，召回缓存不重复计）：{json.dumps(prior_stage,ensure_ascii=False)}','',
        f'本轮实际新增合计：{json.dumps(total,ensure_ascii=False)}。失败请求若未返回用量，总token为未知，known_input/output仅表示已返回的用量下限，不能把未知记为0。单价未配置，不换算人民币。没有重建文档向量。','', '## 逐题答案','']
    def esc(x):return str(x or '空').replace('|','\\|').replace('\n',' ')
    for group in GROUPS:
        lines += [f'### {GROUPS[group]}','', '| ID | 标准答案 | 扩窗＋原回答 | 目标取证＋原回答 | 扩窗＋字段约束 | 目标取证＋字段约束 |', '|---|---|---|---|---|---|']
        for r in [r for r in rows if r['group']==group and r['arm']=='adjacent_original']:
            values=[next(x['answer'] for x in rows if x['group']==group and x['id']==r['id'] and x['arm']==a) for a in ARMS]
            lines.append('| '+' | '.join(map(esc,[r['id'],r['gold_answer'],*values]))+' |')
        lines.append('')
    lines+=['## 解释边界','', '这是单次生成、10道新验证题的小样本试验。已见案例包括此前失败案例，成绩可能明显偏乐观，不合并为验证准确率。温度0/固定seed不保证API返回完全一致。AnswerEM仍按原评估器计算，没有事后改标准答案或重写输出。原文引用校验只证明连续字面出处，不证明关系正确。字段规划可能误解问题；目标窗口也可能选择错误实体。最终引用选择可能改变输出文档顺序，另列生成前命中。']
    (out/'tables.md').write_text('\n'.join(lines)+'\n')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='output/target_reader_20261020')
    print(analyze(p.parse_args().root))

"""Offline stage coverage and paired evaluation for document allocation trials."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from ir2026 import read_jsonl
from retrieval.index import save_json
from retrieval.selection_experiment import ARMS
from retrieval.settings import ROOT, fingerprint, public_settings
from retrieval.target_analysis import measured, add, number

GROUPS={'dev_seen10':'已见诊断10题','dev_new10':'新增验证10题'}
TITLES={'baseline':'原方案','pool_only':'仅文档候选','reader_only':'仅阅读补位','pool_reader':'两项合用'}
def read(p):return json.loads(p.read_text())
def last(es,name):return [e for e in es if e['tool']==name][-1]
def docs(hits):return list(dict.fromkeys(h['doc_id'] for h in hits))

def analyze(root):
    root=Path(root);plan=read(root/'experiment_plan.json');cfg=read(root/'frozen_config.json')
    assert hashlib.sha256((root/'frozen_config.json').read_bytes()).hexdigest()==plan['config_sha256']
    for n,h in plan['code_fingerprints'].items():assert fingerprint((root/'frozen_code'/n).read_text())==h
    summaries=[];rows=[];pairs=[];resources=[]
    for group,title in GROUPS.items():
        trial=root/group;ex=read(trial/'experiment.json');source=Path(ex['source_run']);old=read(source/'run_info.json')
        qs=read_jsonl(source/'questions.jsonl');qids=[q['id'] for q in qs]
        assert qids==plan['groups'][group]==ex['query_ids']
        assert ex['code_fingerprints']==plan['code_fingerprints'] and ex['settings']==public_settings(cfg)
        assert ex['arms']=={k:list(v) for k,v in ARMS.items()}
        labels={r['id']:r for r in read_jsonl(ROOT/f'datas/{old["split"]}_labels.jsonl')}
        canonical={};shared={r['id']:r for r in read_jsonl(trial/'shared_pool/results.jsonl')}
        assert list(shared)==qids
        for q in qs:
            es=read_jsonl(source/'traces'/f'{q["id"]}.jsonl')
            canonical[q['id']]={'recall':[e['output'] for e in es if e['tool'] in ('bm25_search','dense_search')],
                'pool':last(es,'rrf_fusion')['output'],'rank':([e for e in es if e['tool']=='selected_ranking'] or [e for e in es if e['tool']=='rerank'])[-1]['output']}
        source_map={}
        for arm,(pool,reader) in ARMS.items():
            d=trial/arm;info=read(d/'run_info.json')
            assert info['settings']=={**public_settings(cfg),'final_candidate_strategy':pool,'reader_selection':reader,'reader_rerank_seed':10}
            assert info['index_fingerprint']==old['index_fingerprint'] and info['code_fingerprints']==ex['code_fingerprints']
            results=read_jsonl(d/'results.jsonl');assert [r['id'] for r in results]==qids
            with (d/'per_query.csv').open() as f:metrics={r['id']:r for r in csv.DictReader(f)}
            current=[]
            for q,r in zip(qs,results):
                qid=q['id'];gold=set(labels[qid]['gold_doc_ids']);es=read_jsonl(d/'traces'/f'{qid}.jsonl')
                assert [e['output'] for e in es if e['tool'] in ('bm25_search','dense_search')]==canonical[qid]['recall']
                fs=[e for e in es if e['tool']=='rrf_fusion'];rs=[e for e in es if e['tool']=='selected_ranking'];rr=[e for e in es if e['tool']=='structured_evidence_read'];ans=[e for e in es if e['tool']=='structured_evidence_answer']
                hits=fs[-1]['output']['hits'] if fs else [];ranked=rs[-1]['output']['hits'] if rs else []
                if fs:
                    if pool=='anchored_branch':expected=canonical[qid]
                    else:
                        se=read_jsonl(trial/'shared_pool/traces'/f'{qid}.jsonl');expected={'pool':last(se,'rrf_fusion')['output'],'rank':last(se,'rerank')['output']}
                    assert fs[-1]['output']==expected['pool'] and rs[-1]['output']==expected['rank']
                sources=rr[-1]['output']['sources'] if rr else [];rd=[s['doc_id'] for s in sources]
                source_map[arm,qid]={v['doc_id']:v for v in sources}
                for event in es:
                    if event['tool']=='within_document_search':assert event['output']['added_chars']<=cfg['reader_local_extra_chars']
                if rr:assert set(rr[-1]['output'])=={'question','sources'}
                assert len(rd)<=20 and len(rd)==len(set(rd)) and set(rd)<=set(docs(ranked))
                if rd:assert rd[:10]==docs(ranked)[:10]
                assert len(hits)<=200 and sum(h.get('node_level',3)==3 for h in hits)<=100
                row={'group':group,'arm':arm,'id':qid,'question':q['question'],'gold_answer':labels[qid]['answer'],
                    'answer':r['answer'],'status':r['status'],'error':r.get('error'),'answer_em':int(metrics[qid]['answer_em']),
                    'raw_gold':any(h['doc_id'] in gold for e in canonical[qid]['recall'] for h in e['hits']),
                    'pool_gold':bool(gold&set(docs(hits))),'reader_gold':bool(gold&set(rd)),
                    'pre_hit10':bool(gold&set(docs(ranked)[:10])),'hit10':bool(gold&set(r['doc_ids'])),
                    'pool_docs':len(docs(hits)),'pool_nodes':len(hits),'read_docs':len(rd),
                    'read_chars':sum(len(u['text']) for s in sources for u in s['units']),
                    'gold_ranks':{doc:docs(ranked).index(doc)+1 for doc in gold if doc in docs(ranked)},
                    'reader_docs':rd,'model_response':ans[-1]['output']['model_response'] if ans else None,'evidence':r['evidence']}
                current.append(row)
            rows.extend(current);u=measured(d);resources.append(u);m=read(d/'metrics.json')
            summaries.append({'group':group,'arm':arm,'n':len(qids),'metrics':m,'resources':u,
                **{k:sum(r[k] for r in current) for k in ('answer_em','raw_gold','pool_gold','reader_gold','pre_hit10','hit10')},
                **{'mean_'+k:sum(r[k] for r in current)/len(qids) for k in ('pool_docs','pool_nodes','read_chars')},
                'errors':sum(r['status'] in ('error','timeout','budget_exceeded') for r in current)})
        for qid in qids:
            for a,b in [('baseline','reader_only'),('pool_only','pool_reader')]:
                sa,sb=source_map[a,qid],source_map[b,qid]
                assert all(sa[d]==sb[d] for d in set(sa)&set(sb)), 'Shared documents changed source windows'
        resources.append(measured(trial/'shared_pool'))
        lookup={(r['arm'],r['id']):r for r in rows if r['group']==group}
        for a,b,factor in [('baseline','pool_only','候选/原阅读'),('reader_only','pool_reader','候选/补位阅读'),('baseline','reader_only','阅读/原候选'),('pool_only','pool_reader','阅读/文档候选'),('baseline','pool_reader','整体')]:
            for metric in ('pool_gold','reader_gold','hit10','answer_em'):
                pairs.append({'group':group,'factor':factor,'metric':metric,
                    'wins':[q for q in qids if lookup[b,q][metric]>lookup[a,q][metric]],
                    'losses':[q for q in qids if lookup[b,q][metric]<lookup[a,q][metric]]})
    keys=('total_api_requests','model_input_tokens','model_output_tokens','known_input_tokens','known_output_tokens')
    stage={k:add([u[k] for u in resources]) for k in keys};source=measured(root/'dev_new10_source')
    total={k:add([stage[k],source[k]]) for k in keys}
    out=root/'comparison';out.mkdir(exist_ok=True)
    save_json(out/'summary.json',{'summaries':summaries,'paired_effects':pairs,'stage_resources':stage,'fresh_source_resources':source,'total_new_resources':total,
        'checks':'Frozen code/config, preregistered queries, identical six-stream recall, cached baseline and shared alternative rank, top10 preserved, reader budget 20; labels offline only.'})
    save_json(out/'diagnostics.json',rows)
    with (out/'diagnostics.csv').open('w',newline='') as f:
        fields=[k for k in rows[0] if k not in ('model_response','evidence','reader_docs','gold_ranks')];w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['# 文档候选与阅读补位：2×2 对照消融','',
        '已见诊断集：dev第21–30题；新增验证集：dev第31–40题，运行前按文件顺序冻结；dev第41–50题未使用。参数未按新增验证结果调节。样本各10题，不能证明稳定提升。','',
        'A 文档候选：每条召回流对同一文档只投一票，分数为各流首次命中原始片段名次的 1/(60+rank) 之和。按文档分数分配100个叶片段名额，每篇先取一个原片段RRF最高的片段；文档不足才补重复片段。首轮反馈和改写不变，仅最终候选池改变。','',
        'B 阅读补位：保留原重排前10篇，余下10个名额按上述文档共识分数填入，每篇仍用其重排得分最高片段。只选当前候选池内文档，不引入额外召回。','',
        '固定原问题和2条改写、6条召回流、100叶片段与最多100父节点、20篇阅读文档、邻近扩窗、答案模型/提示词/参数。候选策略改变了不同文档数量，因此实际父节点数量和输入token会变化，不能宣称等token。两种阅读策略共享同一候选池的API重排结果；四组答案独立生成。','',
        '新增验证的来源运行使用原feedback流程收集召回，额外生成的原答案没有用于四组比较，但费用计入实际消耗。已见来源的历史调用不计为本轮新增消耗。阶段重放时间不代表端到端时延；固定seed也不保证云端模型完全确定。','',
        '## 阶段覆盖和最终效果','',
        '| 分组 | 方法 | 召回含gold | 候选含gold | 阅读含gold | 生成前Hit@10 | 最终Hit@10 | AnswerEM | 错误 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append('| '+' | '.join([GROUPS[s['group']],TITLES[s['arm']],*[f'{s[k]}/{s["n"]}' for k in ('raw_gold','pool_gold','reader_gold','pre_hit10','hit10','answer_em')],str(s['errors'])])+' |')
    lines+=['','## 配对变化','', '| 分组 | 因素 | 指标 | 改善题号 | 退步题号 |','|---|---|---|---|---|']
    for p in pairs:
        if p['wins'] or p['losses']:lines.append(f'| {GROUPS[p["group"]]} | {p["factor"]} | {p["metric"]} | {", ".join(p["wins"]) or "—"} | {", ".join(p["losses"]) or "—"} |')
    lines+=['','## 输入规模','', '| 分组 | 方法 | 平均候选文档 | 平均重排节点 | 平均阅读字符 | 答案输入token | 答案输出token |','|---|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append(f'| {GROUPS[s["group"]]} | {TITLES[s["arm"]]} | {s["mean_pool_docs"]:.1f} | {s["mean_pool_nodes"]:.1f} | {s["mean_read_chars"]:.0f} | {number(s["resources"]["model_input_tokens"])} | {number(s["resources"]["model_output_tokens"])} |')
    lines+=['','共享新候选池重排的资源：']
    for group in GROUPS:lines+=['',f'- {GROUPS[group]}：`{json.dumps(measured(root/group/"shared_pool"),ensure_ascii=False)}`']
    lines+=['',f'本轮实际新增资源（全部四组、共享重排、新来源运行）：`{json.dumps(total,ensure_ascii=False)}`。API报价未配置，不换算人民币。失败API若缺少usage，总量保留未知，另列已知小计。','',
        '## 逐题答案','']
    for group in GROUPS:
        lines += [f'### {GROUPS[group]}','', '| 题号 | 标准答案 | 原方案 | 仅候选 | 仅阅读 | 合用 |','|---|---|---|---|---|---|']
        lookup={(r['arm'],r['id']):r for r in rows if r['group']==group}
        for q in plan['groups'][group]:
            vals=[q,lookup['baseline',q]['gold_answer']]+[lookup[a,q]['answer'] or f'（{lookup[a,q]["status"]}）' for a in ARMS]
            lines.append('| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in vals)+' |')
    notes=root/'review_notes.md'
    if notes.exists():lines+=['',notes.read_text()]
    (out/'analysis.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'summaries':[{k:s[k] for k in ('group','arm','raw_gold','pool_gold','reader_gold','hit10','answer_em','errors')} for s in summaries],'resources':total},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();analyze(a.root)

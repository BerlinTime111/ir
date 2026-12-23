"""Offline paired output-protocol evaluation; inference never reads labels."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from ir2026 import read_jsonl
from retrieval.index import save_json
from retrieval.protocol_experiment import ARMS
from retrieval.settings import ROOT,fingerprint,public_settings
from retrieval.target_analysis import measured,add,number

GROUPS={'dev21_30':'已见dev21–30','dev31_40':'已见dev31–40','dev41_50':'新增dev41–50'}
TITLES={'baseline':'原方案','format_only':'仅格式','protocol_only':'仅精简协议','protocol_format':'协议＋格式'}
def read(p):return json.loads(p.read_text())
def events(d,qid):return read_jsonl(d/'traces'/f'{qid}.jsonl')
def last(es,name):return [e for e in es if e['tool']==name][-1]
def responses(es):
    ans=[e for e in es if e['tool']=='structured_evidence_answer']
    return ans[-1]['output']['model_response'] if ans else None

def analyze(root):
    root=Path(root);plan=read(root/'experiment_plan.json');cfg=read(root/'frozen_config.json')
    assert hashlib.sha256((root/'frozen_config.json').read_bytes()).hexdigest()==plan['config_sha256']
    for n,h in plan['code_fingerprints'].items():assert fingerprint((root/'frozen_code'/n).read_text())==h
    rows=[];summaries=[];pairs=[];resources=[];allshared={}
    for group in GROUPS:
        trial=root/group;exp=read(trial/'experiment.json');source=Path(exp['source_run']);old=read(source/'run_info.json')
        qs=read_jsonl(source/'questions.jsonl');qids=[q['id'] for q in qs]
        assert qids==plan['groups'][group]==exp['query_ids'] and exp['settings']==public_settings(cfg)
        assert exp['code_fingerprints']==plan['code_fingerprints'] and exp['arms']=={k:list(v) for k,v in ARMS.items()}
        labels={r['id']:r for r in read_jsonl(ROOT/f'datas/{old["split"]}_labels.jsonl')}
        original={r['id']:r for r in read_jsonl(source/'results.jsonl')};canon={q:events(source,q) for q in qids}
        shared={q:events(trial/'shared_protocol',q) for q in qids}
        shared_results={r['id']:r for r in read_jsonl(trial/'shared_protocol/results.jsonl')}
        assert list(shared_results)==qids
        arm_results={};arm_events={}
        for arm,(protocol,fmt) in ARMS.items():
            d=trial/arm;info=read(d/'run_info.json');rs=read_jsonl(d/'results.jsonl')
            assert [r['id'] for r in rs]==qids and info['index_fingerprint']==old['index_fingerprint']
            assert info['code_fingerprints']==plan['code_fingerprints']
            assert info['settings']=={**public_settings(cfg),'reader_output_protocol':protocol,'reader_answer_format':fmt}
            with (d/'per_query.csv').open() as f:metrics={r['id']:r for r in csv.DictReader(f)}
            current=[]
            for q,r in zip(qs,rs):
                qid=q['id'];es=events(d,qid);arm_results[arm,qid]=r;arm_events[arm,qid]=es
                for stage in ('rrf_fusion','structured_evidence_read'):
                    assert last(es,stage)['output']==last(canon[qid],stage)['output']
                original_rank=([e for e in canon[qid] if e['tool']=='selected_ranking'] or [e for e in canon[qid] if e['tool']=='rerank'])[-1]['output']
                assert last(es,'selected_ranking')['output']==original_rank
                recall=lambda v:[e['output'] for e in v if e['tool'] in ('bm25_search','dense_search')]
                assert recall(es)==recall(canon[qid])
                response=responses(es);expected=responses(canon[qid] if protocol=='original' else shared[qid])
                # A cached API/parser error need not have a structured answer event.
                if response is not None:assert response==expected
                if arm=='baseline':assert all(r.get(k)==original[qid].get(k) for k in ('status','answer','doc_ids','evidence','error'))
                if arm=='protocol_only':assert all(r.get(k)==shared_results[qid].get(k) for k in ('status','answer','doc_ids','evidence','error'))
                source_units=last(es,'structured_evidence_read')['output']['sources'];gold=set(labels[qid]['gold_doc_ids'])
                ids=[]
                if response:
                    ids=[i for f in response.get('fields',[]) if isinstance(f,dict) for i in f.get('evidence_ids',[])]+response.get('supporting_evidence_ids',[])
                unique=len(set(i for i in ids if isinstance(i,str)))
                known_ids={u['evidence_id'] for v in source_units for u in v['units']}
                invalid_ids=[i for i in ids if not isinstance(i,str) or i not in known_ids]
                row={'group':group,'arm':arm,'id':qid,'question':q['question'],'gold_answer':labels[qid]['answer'],
                    'answer':r['answer'],'status':r['status'],'error':r.get('error'),'answer_em':int(metrics[qid]['answer_em']),
                    'hit10':bool(gold&set(r['doc_ids'])),'reader_gold':bool(gold&{v['doc_id'] for v in source_units}),
                    'citation_ids':unique,'citation_overflow':unique>5,'invalid_citation_ids':invalid_ids,'read_chars':sum(len(u['text']) for v in source_units for u in v['units']),
                    'fields':response.get('fields') if response else None,'model_response':response,'evidence':r['evidence']}
                current.append(row)
            rows.extend(current);m=read(d/'metrics.json');u=measured(d);assert u['total_api_requests']==0
            summaries.append({'group':group,'arm':arm,'n':len(qids),'metrics':m,
                **{k:sum(r[k] for r in current) for k in ('answer_em','hit10','reader_gold','citation_overflow')},
                'valid_nonempty':sum(r['status']=='ok' for r in current),
                'invalid_id_responses':sum(bool(r['invalid_citation_ids']) for r in current),
                'errors':sum(r['status'] in ('error','timeout','budget_exceeded') for r in current)})
        for q in qids:
            for a,b in [('baseline','format_only'),('protocol_only','protocol_format')]:
                ra,rb=arm_results[a,q],arm_results[b,q]
                assert all(ra.get(k)==rb.get(k) for k in ('status','doc_ids','evidence','error'))
                assert responses(arm_events[a,q])==responses(arm_events[b,q])
        lookup={(r['arm'],r['id']):r for r in rows if r['group']==group}
        for a,b,factor in [('baseline','format_only','格式/原协议'),('protocol_only','protocol_format','格式/新协议'),('baseline','protocol_only','协议/原格式'),('format_only','protocol_format','协议/新格式'),('baseline','protocol_format','整体')]:
            for metric in ('answer_em','hit10','citation_overflow'):
                pairs.append({'group':group,'factor':factor,'metric':metric,
                    'up':[q for q in qids if lookup[b,q][metric]>lookup[a,q][metric]],
                    'down':[q for q in qids if lookup[b,q][metric]<lookup[a,q][metric]]})
        u=measured(trial/'shared_protocol');resources.append(u);allshared[group]=u
    keys=('total_api_requests','model_input_tokens','model_output_tokens','known_input_tokens','known_output_tokens')
    stage={k:add([u[k] for u in resources]) for k in keys};source=measured(root/'dev41_50_source');total={k:add([stage[k],source[k]]) for k in keys}
    out=root/'comparison';out.mkdir(exist_ok=True)
    save_json(out/'summary.json',{'summaries':summaries,'paired_effects':pairs,'shared_protocol_resources':allshared,
        'new_protocol_resources':stage,'fresh_source_resources':source,'total_new_resources':total,
        'checks':'Frozen inference code/config; preselected IDs; all arms identical recall/pool/rank/source units; formatting arms identical raw model response/status/citations/documents; replay exactly reproduces cached baseline.'})
    save_json(out/'diagnostics.json',rows)
    with (out/'diagnostics.csv').open('w',newline='') as f:
        fields=[k for k in rows[0] if k not in ('fields','model_response','evidence')];w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['# 答案协议与确定性格式：2×2对照消融','',
        'dev第21–40题为已见诊断；第41–50题按文件顺序预先指定，推理前冻结代码与参数，作为本轮新增验证。test未使用。本轮之后全部50道dev均已参与开发/验证，后续不能再称其为未见验证。','',
        'A格式：只对已被原验证器接受的字段执行确定性序列化。连续的first/middle/last name合成姓名；明确的英文月份完整日期、ISO日期或完整day/month/year组件转换为DD/MM/YYYY。问题已指定日期格式时保持原输出；不完整日期、歧义数字日期、非法日期不猜测。其他字段原样保留，不删额外字段，不补事实，不改引用。','',
        'B精简协议：保留原事实判断提示的前半段，替换JSON输出说明。要求仅输出所问字段、姓名/日期各为整体、每字段1–2个证据ID、全部不超过5个、少量未解线索。没有字段规划API，也没有事后截引用来挽救答案。证据验证规则与2000输出token上限相同。','',
        '各组固定召回、候选池、重排、20篇阅读文档与原文区间、模型、temperature/seed。原协议回答直接从缓存重放；新协议每题仅生成一次，再分别按原格式与新格式渲染。因此A的差异不会混入模型随机变化；B仍是一次云端生成，不能排除随机性。','',
        '共30题×4组=120条评测输出；并非120次新答案API。新验证来源运行生成10份原协议回答，另有30份新协议回答；已见20份原协议回答复用历史缓存。资源将新来源的召回、重排与回答计入，历史缓存不重复收费。','',
        '## 效果','',
        '| 分组 | 方法 | 阅读含gold | 最终Hit@10 | AnswerEM | 合法非空 | 引用超限响应 | 错误输出 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        lines.append('| '+' | '.join([GROUPS[s['group']],TITLES[s['arm']],*[f'{s[k]}/{s["n"]}' for k in ('reader_gold','hit10','answer_em','valid_nonempty')],str(s['citation_overflow']),str(s['errors'])])+' |')
    lines+=['','引用超限按原始完整模型响应统计；被token截断、无可解析JSON的响应单列为错误，不能据此说没有引用问题。同一原始错误在两种渲染组各出现一次，表中错误输出数不等于新增API失败次数。','',
        '## 配对变化','', '| 分组 | 对比 | 指标 | 数值上升题号 | 数值下降题号 |','|---|---|---|---|---|']
    for p in pairs:
        if p['up'] or p['down']:lines.append(f'| {GROUPS[p["group"]]} | {p["factor"]} | {p["metric"]} | {", ".join(p["up"]) or "—"} | {", ".join(p["down"]) or "—"} |')
    lines+=['','citation_overflow下降为改善；EM/Hit上升为改善。格式因素的所有EM变化只反映表示变化，不代表新找到了事实。','',
        '## 本轮新增资源','', '| 用途 | API请求 | 输入token | 输出token |','|---|---:|---:|---:|']
    for label,u in [(GROUPS[g]+'新协议',u) for g,u in allshared.items()]+[('新验证原方案完整来源运行',source),('总计',total)]:
        lines.append(f'| {label} | {u["total_api_requests"]} | {number(u["model_input_tokens"])} | {number(u["model_output_tokens"])} |')
    lines+=['','报价未配置，不估算人民币。API失败未返回usage时，总量保留未知；已知输入/输出小计另存summary.json。缓存重放耗时不代表端到端耗时。','',
        '## 逐题答案','']
    for group in GROUPS:
        lookup={(r['arm'],r['id']):r for r in rows if r['group']==group}
        lines += [f'### {GROUPS[group]}','', '| 题号 | 标准答案 | 原方案 | 仅格式 | 仅协议 | 两项合用 |','|---|---|---|---|---|---|']
        for q in plan['groups'][group]:
            vals=[q,lookup['baseline',q]['gold_answer']]+[lookup[a,q]['answer'] or f'（{lookup[a,q]["status"]}）' for a in ARMS]
            lines.append('| '+' | '.join(str(v).replace('|','/').replace('\n',' ') for v in vals)+' |')
        lines.append('')
    notes=root/'review_notes.md'
    if notes.exists():lines+=['',notes.read_text()]
    (out/'analysis.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'summaries':summaries,'resources':total},ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();analyze(a.root)

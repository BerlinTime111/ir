"""Matched 2x2 target-relation / answer-contract trial. No inference labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time

from ir2026 import Corpus, CorpusTools, read_jsonl, write_jsonl
from retrieval.api import QueryTimeout, redact
from retrieval.branch_reader import BranchReader
from retrieval.cli import alarm_handler, summarize_run, validate_and_evaluate
from retrieval.index import HybridIndex, save_json
from retrieval.pipeline import QuerySession
from retrieval.settings import ROOT, fingerprint, load_settings, local_path, public_settings
from retrieval.target_reader import ensure_plan

ARMS = {"adjacent_original":("adjacent",False),"target_original":("target",False),
        "adjacent_contract":("adjacent",True),"target_contract":("target",True)}
ALLOWED = {"reader_local_mode","reader_target_schema_enabled","reader_target_plan_tokens","experiment_label"}


def experiment(cfg, source, output):
    source,output=Path(source),Path(output)
    old=json.loads((source/'run_info.json').read_text())
    if old['split'] not in ('train','dev'):
        raise ValueError('Trials are limited to train/dev')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose a new output directory')
    public=public_settings(cfg)
    changed={k for k in set(public)|set(old['settings']) if public.get(k)!=old['settings'].get(k)}
    if changed-ALLOWED:
        raise ValueError(f'Base settings changed: {sorted(changed-ALLOWED)}')
    questions=read_jsonl(source/'questions.jsonl')
    cached={}
    for q in questions:
        trace=read_jsonl(source/'traces'/f'{q["id"]}.jsonl')
        ranks=[e for e in trace if e['tool']=='selected_ranking'] or [e for e in trace if e['tool']=='rerank']
        if not ranks or ranks[-1].get('error') or ranks[-1]['arguments'].get('branch_rerank',False):
            raise ValueError('Complete global ranking required')
        fusion=[e for e in trace if e['tool']=='rrf_fusion'][-1]
        recall=[e for e in trace if e['tool'] in ('bm25_search','dense_search')]
        cached[q['id']]=(recall,fusion,ranks[-1])
    index=HybridIndex(cfg,dense=False)
    if index.manifest['fingerprint']!=old['index_fingerprint']:
        index.close();raise ValueError('Index mismatch')
    names=('target_reader.py','target_experiment.py','intradoc.py','branch_reader.py','pipeline.py','api.py')
    hashes={name:fingerprint((ROOT/'retrieval'/name).read_text()) for name in names}
    output.mkdir(parents=True)
    (output/'shared_plan/traces').mkdir(parents=True)
    save_json(output/'experiment.json',{'source_run':str(source.resolve()),'split':old['split'],
        'settings':public,'code_fingerprints':hashes,'arms':ARMS,'query_ids':[q['id'] for q in questions],
        'resource_scope':'Shared question-only plans charged once; each arm evidence selection/answer only. Recall/ranking cached.'})
    for name,(mode,contract) in ARMS.items():
        d=output/name;(d/'traces').mkdir(parents=True)
        settings={**public,'reader_local_mode':mode,'reader_target_schema_enabled':contract}
        save_json(d/'run_info.json',{**old,'mode':'demo','method':'target-factorial','variant':name,
            'settings':settings,'settings_fingerprint':fingerprint(settings),'source_run':str(source.resolve()),
            'cached_recall':True,'cached_rerank':True,'code_fingerprints':hashes,
            'resource_scope':'Evidence selection and answer only; shared planning charged under ../shared_plan',
            'entrypoint':'python -m retrieval.target_experiment'})
        write_jsonl(d/'questions.jsonl',questions)
    results={name:[] for name in ARMS};planning=[]
    corpus=Corpus(ROOT/'corpus')
    previous=signal.signal(signal.SIGALRM,alarm_handler)
    try:
        for number,q in enumerate(questions,1):
            pt=CorpusTools(corpus,q['id'],old['limits'],output/'shared_plan/traces'/f'{q["id"]}.jsonl',method_type='retrieval')
            ps=QuerySession(cfg,index,q,pt,'branch_reader');plan=None;plan_error=None
            signal.setitimer(signal.ITIMER_REAL,old['limits']['max_seconds'])
            try:plan=ensure_plan(ps)
            except Exception as exc:
                plan_error=redact(f'{type(exc).__name__}: {exc}')
                ps.log('plan_failure',{}, {'error':plan_error},[],time.monotonic())
            finally:signal.setitimer(signal.ITIMER_REAL,0)
            planning.append({'id':q['id'],'status':'error' if plan_error else 'ok','plan':plan,'error':plan_error,
                'usage':{**ps.client.usage(),'elapsed_seconds':round(time.monotonic()-pt.started,4)}})
            write_jsonl(output/'shared_plan/plans.jsonl',planning)
            save_json(output/'shared_plan/resource_summary.json',summarize_run(planning))
            recall,fusion,ranking=cached[q['id']]
            for name,(mode,contract) in ARMS.items():
                d=output/name
                tools=CorpusTools(corpus,q['id'],old['limits'],d/'traces'/f'{q["id"]}.jsonl',method_type='retrieval')
                s=QuerySession({**cfg,'reader_local_mode':mode,'reader_target_schema_enabled':contract},index,q,tools,'branch_reader')
                signal.setitimer(signal.ITIMER_REAL,old['limits']['max_seconds'])
                try:
                    for e in [*recall,fusion]:
                        s.log(e['tool'],{**e['arguments'],'cached':True},e['output'],e['doc_ids'],time.monotonic())
                    ranked=s.enrich(ranking['output']['hits']);candidates=s.enrich(fusion['output']['hits'])
                    s.log('selected_ranking',{'cached':True},{'hits':s.summary(ranked)},[h['doc_id'] for h in ranked],time.monotonic())
                    s.publish(ranked)
                    if mode=='target' or contract:
                        if plan_error:raise ValueError(plan_error)
                        s.target_plan=plan
                        s.log('answer_target_plan',{'cached_shared':True,'question_only':True},plan,[],time.monotonic())
                    BranchReader(s).answer(ranked,candidates)
                except Exception as exc:
                    error=redact(f'{type(exc).__name__}: {exc}')
                    s.result.update(answer='',status='timeout' if isinstance(exc,(QueryTimeout,TimeoutError)) else 'error',error=error)
                    tools._record('pipeline_failure',{}, {'error':error},[],time.monotonic(),error=error)
                finally:signal.setitimer(signal.ITIMER_REAL,0)
                s.result.update(id=q['id'],usage={**s.client.usage(),'tool_calls':0,'trace_events':len(tools.trace),
                    'tool_calls_complete':True,'elapsed_seconds':round(time.monotonic()-tools.started,4)})
                results[name].append(s.result)
                write_jsonl(d/'results.jsonl',results[name]);save_json(d/'resource_summary.json',summarize_run(results[name]))
                print(f'{number}/{len(questions)} {name} {q["id"]} {s.result["status"]} {s.result["answer"][:120]}',flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous);index.close()
    for name in ARMS:validate_and_evaluate(output/name,old['split'],old['partial_run'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/retrieval_target_reader.json')
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();experiment(load_settings(a.config),local_path(a.source),local_path(a.output))

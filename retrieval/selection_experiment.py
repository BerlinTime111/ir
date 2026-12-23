"""Matched final-pool / reader-document selection trial; no inference labels."""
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

ARMS={'baseline':('anchored_branch','rerank'), 'pool_only':('document_consensus','rerank'),
      'reader_only':('anchored_branch','document_consensus'), 'pool_reader':('document_consensus','document_consensus')}
CODE=('document_selection.py','selection_experiment.py','branch_reader.py','pipeline.py','settings.py','hierarchy.py','intradoc.py','api.py')

def experiment(cfg, source, output):
    source,output=Path(source),Path(output)
    old=json.loads((source/'run_info.json').read_text());public=public_settings(cfg)
    if old['split'] not in ('train','dev'):raise ValueError('Development splits only')
    if public!=old['settings']:raise ValueError('Source settings differ')
    if output.exists() and any(output.iterdir()):raise ValueError('Output must be new')
    questions=read_jsonl(source/'questions.jsonl');cached={}
    for q in questions:
        es=read_jsonl(source/'traces'/f'{q["id"]}.jsonl')
        recall=[e for e in es if e['tool'] in ('bm25_search','dense_search')]
        fusion=[e for e in es if e['tool']=='rrf_fusion'][-1]
        ranking=([e for e in es if e['tool']=='selected_ranking'] or [e for e in es if e['tool']=='rerank'])[-1]
        if len(recall)!=6 or ranking.get('error'):raise ValueError('Complete six-stream recall required')
        cached[q['id']]=(recall,fusion,ranking)
    index=HybridIndex(cfg,dense=False)
    if index.manifest['fingerprint']!=old['index_fingerprint']:raise ValueError('Index mismatch')
    hashes={name:fingerprint((ROOT/'retrieval'/name).read_text()) for name in CODE}
    output.mkdir(parents=True)
    save_json(output/'experiment.json',{'source_run':str(source.resolve()),'settings':public,'arms':ARMS,
        'query_ids':[q['id'] for q in questions],'code_fingerprints':hashes,
        'resource_scope':'Cached recall and baseline rerank; alternative pool rerank shared once; four independent answers.'})
    names=[*ARMS,'shared_pool'];results={n:[] for n in names}
    for name in names:
        d=output/name;(d/'traces').mkdir(parents=True)
        pool,reader=ARMS.get(name,('document_consensus','rerank'))
        settings={**public,'final_candidate_strategy':pool,'reader_selection':reader,'reader_rerank_seed':10}
        save_json(d/'run_info.json',{**old,'mode':'demo','method':'selection-factorial','variant':name,
            'settings':settings,'settings_fingerprint':fingerprint(settings),'source_run':str(source.resolve()),
            'code_fingerprints':hashes,'cached_recall':True,'entrypoint':'python -m retrieval.selection_experiment'})
        write_jsonl(d/'questions.jsonl',questions)
    corpus=Corpus(ROOT/'corpus');previous=signal.signal(signal.SIGALRM,alarm_handler)
    def persist(name,s):
        s.result.update(id=s.question['id'],usage={**s.client.usage(),'tool_calls':0,'trace_events':len(s.tools.trace),
            'tool_calls_complete':True,'elapsed_seconds':round(time.monotonic()-s.tools.started,4)})
        results[name].append(s.result);d=output/name
        write_jsonl(d/'results.jsonl',results[name]);save_json(d/'resource_summary.json',summarize_run(results[name]))
    def session(name,q):
        pool,reader=ARMS.get(name,('document_consensus','rerank'))
        tools=CorpusTools(corpus,q['id'],old['limits'],output/name/'traces'/f'{q["id"]}.jsonl',method_type='retrieval')
        return QuerySession({**cfg,'final_candidate_strategy':pool,'reader_selection':reader,'reader_rerank_seed':10},index,q,tools,'branch_reader')
    def fail(s,exc):
        error=redact(f'{type(exc).__name__}: {exc}')
        s.result.update(answer='',status='timeout' if isinstance(exc,(QueryTimeout,TimeoutError)) else 'error',error=error)
        s.tools._record('pipeline_failure',{}, {'error':error},[],time.monotonic(),error=error)
    try:
        for number,q in enumerate(questions,1):
            recall,fusion,ranking=cached[q['id']];rankings=[e['output']['hits'] for e in recall]
            s=session('shared_pool',q);shared_error=None
            signal.setitimer(signal.ITIMER_REAL,old['limits']['max_seconds'])
            try:
                alt_pool=s.candidates(rankings);alt_rank=s.rerank(alt_pool)
                s.result['status']='ok'
            except Exception as exc:shared_error=exc;fail(s,exc)
            finally:signal.setitimer(signal.ITIMER_REAL,0)
            persist('shared_pool',s)
            base_pool=s.enrich(fusion['output']['hits']);base_rank=s.enrich(ranking['output']['hits'])
            for name,(pool,reader) in ARMS.items():
                s=session(name,q);s.recall_rankings=rankings
                signal.setitimer(signal.ITIMER_REAL,old['limits']['max_seconds'])
                try:
                    for e in recall:s.log(e['tool'],{**e['arguments'],'cached':True},e['output'],e['doc_ids'],time.monotonic())
                    if pool=='document_consensus' and shared_error:raise shared_error
                    candidates,ranked=(alt_pool,alt_rank) if pool=='document_consensus' else (base_pool,base_rank)
                    s.log('rrf_fusion',{'cached':True,'policy':pool},{'hits':s.summary(candidates)},[h['doc_id'] for h in candidates],time.monotonic())
                    s.log('selected_ranking',{'cached':True},{'hits':s.summary(ranked)},[h['doc_id'] for h in ranked],time.monotonic())
                    s.publish(ranked);BranchReader(s).answer(ranked,candidates)
                except Exception as exc:fail(s,exc)
                finally:signal.setitimer(signal.ITIMER_REAL,0)
                persist(name,s)
                print(f'{number}/{len(questions)} {name} {q["id"]} {s.result["status"]} {s.result["answer"][:100]}',flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous);index.close()
    for name in ARMS:validate_and_evaluate(output/name,old['split'],old['partial_run'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/retrieval_intradoc_adjacent.json')
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();experiment(load_settings(a.config),local_path(a.source),local_path(a.output))

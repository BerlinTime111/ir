"""Paired answer protocol / deterministic formatting trial. No inference labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import signal
import time
from ir2026 import Corpus,CorpusTools,read_jsonl,write_jsonl
from retrieval.api import QueryTimeout,redact
from retrieval.answer_protocol import PROTOCOL_SCHEMA
from retrieval.branch_reader import BranchReader,READER_SYSTEM
from retrieval.cli import alarm_handler,summarize_run,validate_and_evaluate
from retrieval.index import HybridIndex,save_json
from retrieval.pipeline import QuerySession
from retrieval.settings import ROOT,fingerprint,load_settings,local_path,public_settings

ARMS={'baseline':('original','original'),'format_only':('original','canonical'),
      'protocol_only':('compact','original'),'protocol_format':('compact','canonical')}
CODE=('answer_protocol.py','protocol_experiment.py','branch_reader.py','pipeline.py','settings.py','intradoc.py','api.py')

def source_settings_match(cfg,old):
    public=public_settings(cfg);neutral={'final_candidate_strategy':'anchored_branch','reader_selection':'rerank','reader_rerank_seed':10}
    return all(public.get(k,neutral.get(k))==old.get(k,neutral.get(k)) for k in set(public)|set(old))

def experiment(cfg,source,output):
    source,output=Path(source),Path(output);old=json.loads((source/'run_info.json').read_text())
    if old['split'] not in ('train','dev'):raise ValueError('Development splits only')
    if not source_settings_match(cfg,old['settings']):raise ValueError('Unexpected source settings')
    if output.exists() and any(output.iterdir()):raise ValueError('Use a new output directory')
    qs=read_jsonl(source/'questions.jsonl');original={r['id']:r for r in read_jsonl(source/'results.jsonl')};cached={}
    for q in qs:
        es=read_jsonl(source/'traces'/f'{q["id"]}.jsonl')
        ranks=[e for e in es if e['tool']=='selected_ranking'] or [e for e in es if e['tool']=='rerank']
        reads=[e for e in es if e['tool']=='structured_evidence_read'];answers=[e for e in es if e['tool']=='structured_evidence_answer']
        if not ranks or not reads:raise ValueError('Complete cached reading request required')
        if set(reads[-1]['output'])!={'question','sources'}:raise ValueError('Unexpected prior reader contract')
        cached[q['id']]=([e for e in es if e['tool'] in ('bm25_search','dense_search')],
            [e for e in es if e['tool']=='rrf_fusion'][-1],ranks[-1],reads[-1],answers[-1] if answers else None)
        if answers and answers[-1]['arguments']['system_prompt']!=READER_SYSTEM:raise ValueError('Original prompt differs')
    index=HybridIndex(cfg,dense=False);corpus=Corpus(ROOT/'corpus')
    if index.manifest['fingerprint']!=old['index_fingerprint']:raise ValueError('Index mismatch')
    hashes={n:fingerprint((ROOT/'retrieval'/n).read_text()) for n in CODE};output.mkdir(parents=True)
    save_json(output/'experiment.json',{'source_run':str(source.resolve()),'query_ids':[q['id'] for q in qs],
        'arms':ARMS,'settings':public_settings(cfg),'code_fingerprints':hashes,
        'resource_scope':'Original response cached; one compact response per query shared across formatting arms. Replay arms incur zero API calls.'})
    results={n:[] for n in [*ARMS,'shared_protocol']}
    for n in results:
        d=output/n;(d/'traces').mkdir(parents=True)
        protocol,fmt=ARMS.get(n,('compact','original'));settings={**public_settings(cfg),'reader_output_protocol':protocol,'reader_answer_format':fmt}
        save_json(d/'run_info.json',{**old,'mode':'demo','method':'output-protocol-factorial','variant':n,
            'settings':settings,'settings_fingerprint':fingerprint(settings),'code_fingerprints':hashes,
            'source_run':str(source.resolve()),'resource_scope':'Only shared_protocol makes new API calls',
            'entrypoint':'python -m retrieval.protocol_experiment'})
        write_jsonl(d/'questions.jsonl',qs)
    def session(name,q):
        protocol,fmt=ARMS.get(name,('compact','original'))
        t=CorpusTools(corpus,q['id'],old['limits'],output/name/'traces'/f'{q["id"]}.jsonl',method_type='retrieval')
        return QuerySession({**cfg,'reader_output_protocol':protocol,'reader_answer_format':fmt},index,q,t,'branch_reader')
    def fail(s,error,status='error'):
        s.result.update(answer='',status=status,error=error)
        s.tools._record('pipeline_failure',{}, {'error':error},[],time.monotonic(),error=error)
    def persist(name,s):
        s.result.update(id=s.question['id'],usage={**s.client.usage(),'tool_calls':0,'trace_events':len(s.tools.trace),
            'tool_calls_complete':True,'elapsed_seconds':round(time.monotonic()-s.tools.started,4)})
        results[name].append(s.result);d=output/name
        write_jsonl(d/'results.jsonl',results[name]);save_json(d/'resource_summary.json',summarize_run(results[name]))
    previous=signal.signal(signal.SIGALRM,alarm_handler)
    try:
        for number,q in enumerate(qs,1):
            recall,fusion,ranking,read,answer=cached[q['id']]
            def setup(s):
                for e in [*recall,fusion]:s.log(e['tool'],{**e['arguments'],'cached':True},e['output'],e['doc_ids'],time.monotonic())
                ranked=s.enrich(ranking['output']['hits']);s.publish(ranked)
                s.log('selected_ranking',{'cached':True},ranking['output'],ranking['doc_ids'],time.monotonic())
                s.log('structured_evidence_read',{'cached':True,'document_limit':cfg['reader_documents']},read['output'],read['doc_ids'],time.monotonic())
                return ranked
            s=session('shared_protocol',q);ranked=setup(s);newdata=None;newerror=None
            system=READER_SYSTEM.split('Return JSON',1)[0]+PROTOCOL_SCHEMA
            signal.setitimer(signal.ITIMER_REAL,old['limits']['max_seconds'])
            try:
                newdata=s.client.chat(system,json.dumps(read['output'],ensure_ascii=False),cfg['answer_max_tokens'])
                BranchReader(s).accept(newdata,read['output']['sources'],ranked,system,time.monotonic())
            except Exception as exc:
                newerror=redact(f'{type(exc).__name__}: {exc}');fail(s,newerror,'timeout' if isinstance(exc,(QueryTimeout,TimeoutError)) else 'error')
            finally:signal.setitimer(signal.ITIMER_REAL,0)
            newstatus=s.result['status'];persist('shared_protocol',s)
            for name,(protocol,fmt) in ARMS.items():
                s=session(name,q);ranked=setup(s)
                data=answer['output']['model_response'] if protocol=='original' and answer else newdata if protocol=='compact' else None
                error=original[q['id']].get('error') if protocol=='original' else newerror
                status=original[q['id']]['status'] if protocol=='original' else newstatus
                if error:fail(s,error,status)
                elif data is None:raise ValueError('Missing response without recorded error')
                else:BranchReader(s).accept(data,read['output']['sources'],ranked,READER_SYSTEM if protocol=='original' else system,time.monotonic())
                if name=='baseline':
                    assert all(s.result.get(k)==original[q['id']].get(k) for k in ('answer','status','doc_ids','evidence','error')), 'Replay changed baseline'
                persist(name,s)
                print(f'{number}/{len(qs)} {name} {q["id"]} {s.result["status"]} {s.result["answer"][:100]}',flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous);index.close()
    for name in ARMS:validate_and_evaluate(output/name,old['split'],old['partial_run'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/retrieval_intradoc_adjacent.json');p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();experiment(load_settings(a.config),local_path(a.source),local_path(a.output))

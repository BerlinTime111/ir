import json
import time
from types import SimpleNamespace
import unittest

from ir2026 import POLICY
from retrieval.api import APIError
from retrieval.branch_reader import BranchReader
from retrieval.pipeline import QuerySession
from retrieval.settings import load_settings
from retrieval.target_reader import relation_intervals, validate_plan


class TargetReaderTests(unittest.TestCase):
    def plan(self, question):
        return validate_plan({"target_type":"person", "request_span":"husband", "relation_spans":["husband"],
            "navigation":"acknowledgments", "fields":[{"name":"full_name","kind":"person_name","description":"The husband named in the acknowledgments"}]},question)

    def test_invented_question_span_is_rejected(self):
        with self.assertRaises(APIError):
            self.plan('Who founded this company?')

    def test_unmatched_optional_relation_is_discarded_without_entering_plan(self):
        question='Who is the husband thanked in the dissertation?'
        data=self.plan(question)
        data['relation_spans']=['husband','a guessed person not in the question',None]
        clean=validate_plan(data,question)
        self.assertEqual(clean['relation_spans'],['husband'])
        self.assertNotIn('guessed',json.dumps(clean))

    def test_relation_in_acknowledgments_beats_background_and_contents(self):
        text = 'University research background. ' * 150 + '\nACKNOWLEDGMENTS\n' + 'I thank my teachers. ' * 100
        target = 'My husband, Alex North, supported this research.'
        text += target + ' University research background. ' * 180 + '\nTABLE OF CONTENTS\n'
        text += 'University research in 1990 and awards in 2020. ' * 350
        q = 'Who is the husband thanked in the dissertation from 1990 at the University? The author won an award in 2020.'
        spans, info = relation_intervals(text,q,{'start':0,'end':1600},[(0,1600)],
                    {'reader_local_extra_chars':4000},self.plan(q))
        self.assertTrue(any(target in text[a:b] for a,b in spans))
        self.assertLessEqual(info['added_chars'],4000)
        self.assertTrue(info['selected'][0]['reason'].startswith('target_relation'))

    def test_target_contents_uses_original_offsets(self):
        text = 'Preface. '*400+'\nii TABLE OF CONTENTS\n4 Musical Regions\n5 Conclusions\n'+'Appendix. '*900
        q = 'What chapter precedes Conclusions in the thesis?'
        plan=validate_plan({'target_type':'title','request_span':'What chapter precedes Conclusions',
            'relation_spans':['precedes Conclusions'],'navigation':'contents',
            'fields':[{'name':'title','kind':'title','description':'The preceding chapter title'}]},q)
        spans,_=relation_intervals(text,q,{'start':8000,'end':9000},[(0,600),(8000,9000)],{},plan)
        self.assertTrue(any('4 Musical Regions\n5 Conclusions' in text[a:b] for a,b in spans))

    def reader(self, extra):
        text='My husband, Alex North, encouraged this dissertation research and supported the project.'
        hit={'doc_id':'1','chunk_id':1,'title':'Acknowledgments','text':text,'start':0,'end':len(text),'score':1}
        logs=[]
        def chat(system,request,limit):
            data=json.loads(request)
            self.assertEqual(data['answer_contract']['fields'][0]['name'],'full_name')
            eid=data['sources'][0]['units'][0]['evidence_id']
            fields=[{'name':'full_name','value':'Alex North','evidence_ids':[eid]}]
            if extra:fields.append({'name':'unasked_award','value':'Research Prize','evidence_ids':[eid]})
            return {'fields':fields,'supporting_evidence_ids':[]}
        tools=SimpleNamespace(started=time.monotonic(),limits=POLICY,corpus=SimpleNamespace(text=lambda _:text),
                              record_retrieval=lambda *args:logs.append(args))
        cfg={**load_settings(),'reader_target_schema_enabled':True}
        s=QuerySession(cfg,None,{'question':'Who is the husband?'},tools,'branch_reader',
                       SimpleNamespace(remaining=lambda:600,chat=chat))
        s.target_plan=self.plan(s.question['question']);s.publish([hit])
        BranchReader(s).answer([hit],[hit])
        return s.result

    def test_full_name_is_single_field_and_literal_citation_remains_valid(self):
        result=self.reader(False)
        self.assertEqual(result['answer'],'Alex North')
        self.assertIn('Alex North',result['evidence'][0]['text'])

    def test_unrequested_output_field_is_rejected(self):
        self.assertEqual(self.reader(True)['status'],'no_answer')

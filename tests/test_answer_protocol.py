import copy
import unittest
from retrieval.answer_protocol import render_fields, calendar_date, PROTOCOL_SCHEMA
from retrieval.branch_reader import BranchReader, READER_SYSTEM
import test_branch_reader as fixtures

def fields(*pairs):return [{'name':n,'value':v,'evidence_ids':['e1']} for n,v in pairs]

class AnswerProtocolTests(unittest.TestCase):
    def test_names_and_multiple_requested_fields(self):
        data=fields(('first_name','Jean'),('middle_name','Paul'),('last_name','Smith'),('country','Canada'))
        old=copy.deepcopy(data)
        self.assertEqual(render_fields(data),'Jean Paul Smith; Canada')
        self.assertEqual(data,old)
    def test_do_not_merge_unrelated_or_prefixed_names(self):
        self.assertEqual(render_fields(fields(('first_name','Ann'),('country','UK'),('last_name','Lee'))),'Ann; UK; Lee')
        self.assertEqual(render_fields(fields(('author_first_name','Ann'),('editor_last_name','Lee'))),'Ann; Lee')
    def test_dates_do_not_invent_missing_components_or_resolve_ambiguity(self):
        for raw in ['1998','March 1998','03/04/1998','31 February 2000','29 February 1900','between 1998 and 2000']:
            self.assertEqual(calendar_date(raw),raw)
        for raw in ['29 February 2000','February 29th, 2000','2000-02-29']:
            self.assertEqual(calendar_date(raw),'29/02/2000')
    def test_date_components_and_requested_fields_preserved(self):
        data=fields(('stadium','Orion'),('month','May'),('day','7'),('year','2001'))
        self.assertEqual(render_fields(data),'Orion; 07/05/2001')
        self.assertEqual(render_fields(fields(('date','June 4, 2001')),'Use YYYY-MM-DD'),'June 4, 2001')
        self.assertEqual(render_fields(fields(('date','June 4, 2001'))),'04/06/2001')
    def test_invalid_components_are_not_dropped(self):
        self.assertEqual(render_fields(fields(('day','31'),('month','April'),('year','2001'))),'31; April; 2001')
    def test_original_path_still_has_original_prompt_and_serializer(self):
        s,hits,logs=fixtures.BranchReaderTests().make_session()
        BranchReader(s).answer(hits,hits)
        self.assertEqual(s.result['answer'],'Orion Institute; Chile')
        event=[e for e in logs if e[0]=='structured_evidence_answer'][-1]
        self.assertEqual(event[1]['system_prompt'],READER_SYSTEM)
    def test_compact_keeps_semantic_prefix_and_canonical_is_live(self):
        import json
        s,hits,logs=fixtures.BranchReaderTests().make_session();s.cfg.update(reader_output_protocol='compact',reader_answer_format='canonical')
        def chat(system,request,limit):
            self.assertTrue(system.startswith(READER_SYSTEM.split('Return JSON',1)[0]))
            self.assertIn(PROTOCOL_SCHEMA,system)
            eid=json.loads(request)['sources'][0]['units'][0]['evidence_id']
            return {'fields':[{'name':'first_name','value':'Ann','evidence_ids':[eid]},{'name':'last_name','value':'Lee','evidence_ids':[eid]}],'supporting_evidence_ids':[]}
        s.client.chat=chat;BranchReader(s).answer(hits,hits)
        self.assertEqual(s.result['answer'],'Ann Lee')
    def test_format_never_rescues_unknown_or_excessive_citations(self):
        import json
        s,hits,logs=fixtures.BranchReaderTests().make_session();s.cfg['reader_answer_format']='canonical'
        def chat(system,request,limit):
            ids=[src['units'][0]['evidence_id'] for src in json.loads(request)['sources'][:6]]
            return {'fields':[{'name':'full_name','value':'Ann Lee','evidence_ids':ids}],'supporting_evidence_ids':[]}
        s.client.chat=chat;BranchReader(s).answer(hits,hits)
        self.assertEqual(s.result['status'],'no_answer')
        self.assertEqual(s.result['answer'],'')

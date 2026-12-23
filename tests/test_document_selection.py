import unittest
from retrieval.document_selection import document_consensus, consensus_candidates, consensus_reader

class DocumentSelectionTests(unittest.TestCase):
    def setUp(self):
        self.meta={i:{'doc_id':d} for i,d in enumerate(['a','a','a','b','c','d'],1)}
        self.lookup=self.meta.__getitem__
        self.streams=[[{'chunk_id':i} for i in [1,2,3,4,5]], [{'chunk_id':i} for i in [5,4,6]]]
    def test_one_vote_per_stream_and_original_rank(self):
        scores=dict(document_consensus(self.streams,self.lookup))
        self.assertAlmostEqual(scores['a'],1/61)
        self.assertAlmostEqual(scores['b'],1/64+1/62)
        self.assertAlmostEqual(scores['c'],1/65+1/61)
    def test_one_slot_per_doc_before_redundant_chunks(self):
        fused=[{'chunk_id':i,'score':1/i} for i in range(1,7)]
        out=consensus_candidates(fused,self.streams,self.lookup,3)
        self.assertEqual([self.lookup(h['chunk_id'])['doc_id'] for h in out[:3]],['c','b','a'])
        self.assertEqual(len({h['chunk_id'] for h in out}),6)
    def test_reader_preserves_seed_and_best_chunk_without_inventing_docs(self):
        ranked=[{'doc_id':d,'chunk_id':i} for i,d in enumerate(['a','a','b','c','d'])]
        out=consensus_reader(ranked,[('missing',9),('d',8),('b',7)],3,1)
        self.assertEqual([h['doc_id'] for h in out],['a','d','b'])
        self.assertEqual(out[0]['chunk_id'],0)
        self.assertEqual(consensus_reader([],[],20,10),[])
    def test_reader_fills_short_consensus_and_caps_seed(self):
        ranked=[{'doc_id':str(i)} for i in range(4)]
        self.assertEqual(consensus_reader(ranked,[],3,10),ranked[:3])
        self.assertEqual(consensus_reader(ranked,[],3,1),ranked[:3])

import unittest

from retrieval.intradoc import locate, merge, search_text
from retrieval.branch_reader import read_intervals


class IntradocTests(unittest.TestCase):
    def test_page_prefixed_ocr_contents_is_found_outside_original_window(self):
        text = 'Front matter. ' * 220 + '\nii T A B L E O F C O N T E N T S\n1 Introduction\n2 Regional Songs\n3 Conclusions\n' + 'Other prose. ' * 700
        hit = {'start': 8000, 'end': 9000}
        q = 'In the thesis, what chapter precedes Conclusions?'
        original = read_intervals(text, hit, q, {})
        spans, info = locate(text, q, hit, original, {'reader_local_mode': 'search'})
        self.assertFalse(any('Regional Songs' in text[a:b] for a,b in original))
        self.assertTrue(any('Regional Songs' in text[a:b] for a,b in spans))
        self.assertLessEqual(info['added_chars'], 4000)

    def test_direct_relationship_deep_in_document_is_retrieved(self):
        text = 'Administrative regulations and research methods. ' * 250
        target = 'I thank my husband, Alex North, for his patience during this dissertation.'
        text += target + ' Research methods and policy discussion.' * 300
        hit = {'start': 1500, 'end': 3500}
        original = [(0, 400), (1500, 3500)]
        spans, info = locate(text, 'Who is the husband thanked in the dissertation?', hit, original,
                             {'reader_local_mode': 'search'})
        self.assertTrue(any(target in text[a:b] for a,b in spans))
        self.assertTrue(all(any(x <= a and b <= y for x,y in spans) for a,b in original))
        self.assertEqual(sum(b-a for a,b in spans)-sum(b-a for a,b in original), info['added_chars'])

    def test_adjacent_and_search_share_cap_and_original_offsets(self):
        text = 'The context explains the institution history. ' * 500
        original = [(0, 600), (5000, 7000)]
        for mode in ('adjacent','search'):
            spans, info = locate(text, 'What institution opened here?', {'start':5000,'end':7000}, original,
                                 {'reader_local_mode':mode,'reader_local_extra_chars':2200})
            self.assertLessEqual(info['added_chars'], 2200)
            self.assertEqual(spans, merge(spans))
            self.assertTrue(all(0 <= a < b <= len(text) for a,b in spans))
        self.assertEqual(locate(text, '', {}, original, {})[0], original)

    def test_normalization_is_separate_from_original_source(self):
        text='S c h o l a r s published this text.'
        self.assertIn('scholars', search_text(text))
        self.assertEqual(text,'S c h o l a r s published this text.')

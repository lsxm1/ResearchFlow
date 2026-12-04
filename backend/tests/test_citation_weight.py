"""引用含金量判定的纯函数测试。

官方赛题模块四要求「具备引用含金量筛选机制，自动剔除应付式引用」。
这里测的是判定依据本身：编号制与作者-年份制都要能对上，
"对不上"要老实返回无法判定，而不是硬给一个"引用很弱"。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import lineage  # noqa: E402


class MarkerTest(unittest.TestCase):
    def test_single_marker(self):
        self.assertEqual(lineage._markers('see [11] for details'), {11})

    def test_group_marker(self):
        self.assertEqual(lineage._markers('as shown [3, 7, 11]'), {3, 7, 11})

    def test_no_marker(self):
        self.assertEqual(lineage._markers('no citation here'), set())


class AuthorYearTest(unittest.TestCase):
    def test_plain_two_author_entry(self):
        probe = lineage.author_year_probe(
            'Ashish Vaswani, Noam Shazeer, Niki Parmar. 2017. Attention is all you need.')
        self.assertEqual((probe['surname'], probe['year']), ('Vaswani', '2017'))

    def test_middle_initial_and_and_join(self):
        probe = lineage.author_year_probe(
            'William B Dolan and Chris Brockett. 2005. Automatically constructing a corpus.')
        self.assertEqual(probe['surname'], 'Dolan')
        self.assertEqual(probe['year'], '2005')

    def test_initial_first_name(self):
        probe = lineage.author_year_probe('Z. Chen, H. Zhang, X. Zhang. 2018. Quora question pairs.')
        self.assertEqual(probe['surname'], 'Chen')

    def test_pattern_matches_et_al_with_dot(self):
        """'et al.' 中间有句点，正则若用 [^.] 就永远匹配不到——这是实测踩过的坑。"""
        probe = lineage.author_year_probe('Ashish Vaswani, Noam Shazeer. 2017. Attention.')
        self.assertTrue(probe['pattern'].search('in the Transformer (Vaswani et al., 2017).'))
        self.assertTrue(probe['pattern'].search('described in Vaswani et al. (2017) and released'))
        self.assertFalse(probe['pattern'].search('Vaswani wrote nothing here.'))

    def test_entry_without_year_is_rejected(self):
        self.assertIsNone(lineage.author_year_probe('Anonymous submission under review.'))


class EntryMarkerTest(unittest.TestCase):
    def test_numbered_entry(self):
        entries = [(3, '[11] Ashish Vaswani, Noam Shazeer. 2017. Attention is all you need.', 'c1')]
        hit = lineage.entry_marker(entries, 'Attention Is All You Need')
        self.assertEqual(hit['marker'], 11)
        self.assertEqual(hit['page'], 3)

    def test_untitled_short_target(self):
        """标题有效词少于 3 个时不给判定——过短的匹配等于猜。"""
        self.assertIsNone(lineage.entry_marker([(1, '[1] Attention.', 'c')], 'Attention'))

    def test_missing_title(self):
        entries = [(1, '[1] Someone. 2020. A different paper entirely.', 'c')]
        self.assertIsNone(lineage.entry_marker(entries, 'Attention Is All You Need'))


if __name__ == '__main__':
    unittest.main()

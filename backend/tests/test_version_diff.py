"""版本差异对比的测试。

要守住的边界（每一条都对应一个真实踩过的坑，不是假设）：
1. 连字（ﬁ→fi）与行末断词不能算作内容修订；
2. 参考文献整体重编号不能伪装成"上百句改写"——要单独计数；
3. 块边界把句子切断时，必须先把句子接回去再对齐，否则同一句被判成删一句加一句；
4. 词级差异标记的拼接结果必须能还原原句（不能吞字、不能乱序）；
5. 两篇不是同一篇论文时，必须给出警告——否则数字看着专业、结论是错的。
"""
import os
import sys
import unittest
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))
os.environ['RF_MODEL_MODE'] = 'disabled'
os.environ['RF_MODEL_BASE_URL'] = ''
os.environ['RF_MODEL_NAME'] = ''
os.environ['RF_MODEL_API_KEY'] = ''

from app import version_diff as vd  # noqa: E402
from app.db import connect, init_db  # noqa: E402

OLD, NEW, OTHER = 'diff-old', 'diff-new', 'diff-other'


def unit(text, page=1, section='abstract', kind='paragraph', seq=1):
    return {'page': page, 'seq': seq, 'kind': kind, 'section': section, 'block_id': f'b{seq}',
            'text': text, 'norm': vd.norm(text), 'key': vd.key_of(text)}


def seed():
    init_db()
    rows = []
    with connect() as con:
        con.executemany(
            'INSERT OR IGNORE INTO documents(id,filename,sha256,title,arxiv_id,version) '
            'VALUES (?,?,?,?,?,?)',
            [(OLD, 'attention_v1.pdf', 'b' * 64, 'Attention Is All You Need', '1706.03762', 1),
             (NEW, 'attention_v7.pdf', 'c' * 64, 'Attention Is All You Need', '1706.03762', 7),
             (OTHER, 'gpt3.pdf', 'd' * 64, 'Language Models are Few-Shot Learners', '2005.14165', 1)])

        def add(doc, prefix, blocks):
            for seq, (page, kind, text, section, column) in enumerate(blocks, start=1):
                rows.append((f'{prefix}{seq}', doc, page, seq, kind, text, section, column))

        # 两版故意写成完全不同的正文：用来验证"一致率过低"的警告会触发。
        add(OLD, 'o', [
            (1, 'title', 'Attention Is All You Need', '', -1),
            (1, 'footer', 'arXiv:1706.03762v1  [cs.CL]  12 Jun 2017', '', -1),
            (1, 'heading', 'Abstract', '', -1),
            (1, 'paragraph', 'Recurrent neural networks process sequences one step at a time.', 'abstract', 0),
            (1, 'paragraph', 'We propose a network based only on attention mechanisms.', 'abstract', 0),
            (2, 'paragraph', 'The encoder is a stack of six identical layers.', '3.1', 0),
        ])
        add(NEW, 'n', [
            (1, 'title', 'Attention Is All You Need', '', -1),
            (1, 'footer', 'arXiv:1706.03762v7  [cs.CL]  2 Aug 2023', '', -1),
            (1, 'heading', 'Abstract', '', -1),
            (1, 'paragraph', 'Provided proper attribution is provided by Google for reproduction.', 'abstract', 0),
            (1, 'paragraph', 'Listing order of the equal contributors is random in this version.', 'abstract', 0),
            (2, 'paragraph', 'Hardware budgets and optimizer settings changed across editions.', '5.4', 0),
            (2, 'paragraph', 'Three new ablation tables were added to the appendix.', '6.1', 0),
        ])
        add(OTHER, 'p', [
            (1, 'title', 'Language Models are Few-Shot Learners', '', -1),
            (1, 'paragraph', 'We train GPT-3 and evaluate it on many tasks without gradients.', 'abstract', 0),
        ])
    with connect() as con:
        con.executemany(
            'INSERT INTO blocks(id,document_id,page,seq,kind,text,section,column_no,bbox) '
            'VALUES (?,?,?,?,?,?,?,?,?)',
            [(*row, '[0,0,100,50]') for row in rows])


class NormalizeTest(unittest.TestCase):
    def test_ligature_is_not_a_change(self):
        """v1 用 U+FB01(ﬁ)，v7 用 fi——这是字体差异，不是作者改稿。"""
        self.assertEqual(vd.norm('classiﬁcation'), vd.norm('classification'))

    def test_line_break_hyphen_is_not_a_change(self):
        self.assertEqual(vd.norm('transduc- tion'), vd.norm('transduction'))

    def test_different_hyphen_codepoints_are_one_word(self):
        self.assertEqual(vd.norm('state\u2010of\u2015the\u2212art'), vd.norm('state of the art'))

    def test_key_ignores_citation_numbers(self):
        """引用编号变了但句子没动：key 相同、norm 不同。"""
        old, new = 'as shown in [12] the model scales.', 'as shown in [15] the model scales.'
        self.assertEqual(vd.key_of(old), vd.key_of(new))
        self.assertNotEqual(vd.norm(old), vd.norm(new))

    def test_key_must_normalize_citations_before_stripping_brackets(self):
        """顺序错了就永远匹配不到引用正则（norm 会把方括号当标点删掉）。"""
        self.assertIn('ref', vd.key_of('see [3, 4]'))


class DiffTest(unittest.TestCase):
    def test_citation_only_change_counts_as_renumbered(self):
        left = [unit('we follow the setup of [12] and train for 100k steps.')]
        right = [unit('we follow the setup of [18] and train for 100k steps.')]
        changes, same, renumbered = vd.diff(left, right)
        self.assertEqual((len(changes), same, renumbered), (0, 1, 1))

    def test_substantive_rewrite_is_reported(self):
        left = [unit('the model is based on recurrent networks in an encoder-decoder configuration.')]
        right = [unit('the model is based on networks that include an encoder and a decoder.')]
        changes, same, _renumbered = vd.diff(left, right)
        self.assertEqual(same, 0)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]['type'], 'changed')
        self.assertGreater(changes[0]['score'], 0.6)

    def test_insertion_does_not_shift_the_rest(self):
        """一版多插一句，后面不能整体错位成"改写"。"""
        left = [unit('first sentence about attention here.'), unit('third sentence about position here.')]
        right = [unit('first sentence about attention here.'),
                 unit('a brand new sentence about masking was added.'),
                 unit('third sentence about position here.')]
        changes, same, _ = vd.diff(left, right)
        self.assertEqual(same, 2)
        self.assertEqual([item['type'] for item in changes], ['added'])

    def test_dissimilar_neighbours_are_not_paired(self):
        left = [unit('completely unrelated statement about weather today.')]
        right = [unit('entirely different claim about hardware budgets.')]
        changes, same, _ = vd.diff(left, right)
        self.assertEqual((same, len(changes)), (0, 2))
        self.assertEqual({item['type'] for item in changes}, {'removed', 'added'})

    def test_threshold_controls_pairing(self):
        left = [unit('attention lets every position attend to all positions at once.')]
        right = [unit('attention lets each position attend to all positions at once.')]
        _, _, _high = vd.diff(left, right, threshold=0.95)
        changes, _, _ = vd.diff(left, right, threshold=0.95)
        self.assertEqual(len(changes), 2)  # 门槛过高：认不出是同一句
        changes_low, _, _ = vd.diff(left, right, threshold=0.5)
        self.assertEqual(len(changes_low), 1)


class SentenceFlowTest(unittest.TestCase):
    def test_block_boundary_sentence_is_joined(self):
        """v1 把一句切在 "…and conditional" 处，v7 是完整一句。"""
        blocks = [
            {'kind': 'paragraph', 'page': 1, 'column': 0, 'section': '3.1', 'text': 'We use self-attention and conditional'},
            {'kind': 'paragraph', 'page': 1, 'column': 0, 'section': '3.1', 'text': 'computation in the decoder.'},
        ]
        merged = vd.merge_flow(blocks)
        self.assertEqual(len(merged), 1)
        self.assertIn('conditional computation', merged[0]['text'])

    def test_finished_sentence_is_not_joined(self):
        blocks = [
            {'kind': 'paragraph', 'page': 1, 'column': 0, 'section': '3.1', 'text': 'The encoder is a stack.'},
            {'kind': 'paragraph', 'page': 1, 'column': 0, 'section': '3.1', 'text': 'we decode with attention.'},
        ]
        self.assertEqual(len(vd.merge_flow(blocks)), 2)

    def test_different_columns_are_not_joined(self):
        """把左栏末尾接到右栏开头，是最容易犯的静默错误。"""
        blocks = [
            {'kind': 'paragraph', 'page': 1, 'column': 0, 'section': '3.1', 'text': 'left column ends without a period'},
            {'kind': 'paragraph', 'page': 1, 'column': 1, 'section': '3.1', 'text': 'right column starts lowercase here.'},
        ]
        self.assertEqual(len(vd.merge_flow(blocks)), 2)

    def test_atomic_blocks_are_never_joined(self):
        blocks = [
            {'kind': 'caption', 'page': 1, 'column': 0, 'section': '3', 'text': 'Figure 1: the architecture'},
            {'kind': 'paragraph', 'page': 1, 'column': 0, 'section': '3', 'text': 'we describe it below.'},
        ]
        self.assertEqual(len(vd.merge_flow(blocks)), 2)


class PageBreakTest(unittest.TestCase):
    """段落被分页切断时也必须接回去，但不能靠"页码相邻"就乱接。

    实测 v1 第 1 页末块停在 "...factorization tricks [19] and conditional"，
    续写是第 2 页首块 "computation [29], while also improving..."。同页规则的
    拼接链在这里必然断掉，半句被判成「删一句」，续写被判成「加一句」。
    但跨页不能只比页码：要"上一块贴页底、这一块贴页顶"才算同一段。
    """

    HEIGHTS = {1: 792.0, 2: 792.0}

    def block(self, page, text, bbox, kind='paragraph', section='1', column=-1):
        return {'kind': kind, 'page': page, 'column': column, 'section': section,
                'text': text, 'bbox': bbox, 'seq': page, 'block_id': f'p{page}'}

    def test_paragraph_continues_across_page_break(self):
        bottom = self.block(1, 'improvements through factorization tricks [19] and conditional',
                            [108.0, 569.4, 504.4, 694.0])
        top = self.block(2, 'computation [29], while also improving model performance.',
                         [108.0, 74.3, 505.7, 193.5])
        merged = vd.merge_flow([bottom, top], self.HEIGHTS)
        self.assertEqual(len(merged), 1)
        self.assertIn('and conditional computation [29]', merged[0]['text'])

    def test_mid_page_block_is_not_joined_across_pages(self):
        """上一块只到页面中部：说明页面下方还有别的块，这不是被分页切断的段落。"""
        middle = self.block(1, 'a paragraph that ended without punctuation here',
                            [108.0, 200.0, 504.4, 320.0])
        top = self.block(2, 'another page starts with this lowercase fragment.',
                         [108.0, 74.3, 505.7, 193.5])
        self.assertEqual(len(vd.merge_flow([middle, top], self.HEIGHTS)), 2)

    def test_page_gap_of_two_is_never_joined(self):
        bottom = self.block(1, 'ends midway without a period here', [108.0, 700.0, 504.4, 760.0])
        far = self.block(3, 'third page starts lowercase but unrelated.',
                         [108.0, 74.3, 505.7, 193.5])
        self.assertEqual(len(vd.merge_flow([bottom, far], self.HEIGHTS)), 2)

    def test_missing_geometry_falls_back_to_same_page_only(self):
        """没有 bbox / 页高时不能猜：宁可不拼，也不要把两段无关文字粘起来。"""
        bottom = self.block(1, 'ends midway without a period here', None)
        top = self.block(2, 'next page lowercase start here.', None)
        self.assertEqual(len(vd.merge_flow([bottom, top], self.HEIGHTS)), 2)


class FootnoteTest(unittest.TestCase):
    """脚注夹在正文中间时不挡句子续接，但也不能被悄悄删掉。

    双栏排版把作者贡献脚注排在正文流里（v1 第 1 页就有 "∗Equal contribution."），
    v7 新增了九句作者贡献——那是真实变更，去掉等于替用户决定"这不重要"。
    """

    def test_contribution_footnote_is_detected(self):
        self.assertTrue(vd.is_footnote({'text': '∗Equal contribution. Listing order is random.'}))
        self.assertTrue(vd.is_footnote({'text': '†Work performed while at Google Brain. avaswani@google.com'}))
        self.assertTrue(vd.is_footnote({'text': 'Google Brain noam@google.com'}))

    def test_body_paragraph_is_not_a_footnote(self):
        self.assertFalse(vd.is_footnote(
            {'text': 'The dominant sequence transduction models are based on complex networks.'}))


class WordSegmentTest(unittest.TestCase):
    def test_marking_preserves_both_sentences(self):
        old = 'networks in an encoder-decoder configuration.'
        new = 'networks that include an encoder and a decoder.'
        segments = vd.word_segments(old, new)
        self.assertEqual(''.join(part['text'] for part in segments['old']), old)
        self.assertEqual(''.join(part['text'] for part in segments['new']), new)

    def test_changed_words_are_marked(self):
        segments = vd.word_segments('we train for 100k steps.', 'we train for 300k steps.')
        marked = ''.join(part['text'] for part in segments['new'] if part['t'] == 'ins')
        self.assertIn('300k', marked)
        self.assertNotIn('100k', marked)


class SectionSummaryTest(unittest.TestCase):
    def test_revisions_are_ranked_by_density(self):
        changes = [
            {'type': 'changed', 'old': unit('a', section='3.2'), 'new': unit('b', section='3.2')},
            {'type': 'added', 'old': None, 'new': unit('c', section='3.2')},
            {'type': 'removed', 'old': unit('d', section='5.4'), 'new': None},
        ]
        rows = vd.sections(changes)
        self.assertEqual(rows[0]['section'], '3.2')
        self.assertEqual(rows[0]['total'], 2)
        self.assertEqual(rows[1]['removed'], 1)

    def test_blank_section_gets_a_name(self):
        rows = vd.sections([{'type': 'added', 'old': None, 'new': unit('x', section='')}])
        self.assertEqual(rows[0]['section'], '（无小节标题）')


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed()

    def test_versions_are_found_by_arxiv_id(self):
        found = vd.siblings(OLD)
        self.assertEqual([item['id'] for item in found], [NEW])
        self.assertEqual(found[0]['reason'], 'arXiv 编号相同')

    def test_unrelated_paper_is_not_a_sibling(self):
        self.assertEqual(vd.siblings(OTHER), [])

    def test_build_reports_stats_and_warnings(self):
        stats = vd.build(OLD, NEW)['stats']
        # 双向守恒：旧版的每一句要么没变、要么被删、要么被改写；
        # 新版的每一句要么没变、要么新增、要么是改写的那一侧。
        # 这两个等式任一不成立，说明有句子在对齐过程中被悄悄丢掉了。
        self.assertEqual(stats['old_units'], stats['unchanged'] + stats['removed'] + stats['changed'])
        self.assertEqual(stats['new_units'], stats['unchanged'] + stats['added'] + stats['changed'])
        payload = vd.build(OLD, NEW)
        self.assertTrue(payload['warnings'])  # 故意造的两版正文毫无重合，必须警告
        # 判定"是不是同一篇论文"看正文重合度，不看整体一致率：
        # 两篇毫不相干的论文也能靠 "Abstract" 这种恒同标题凑出一致率。
        self.assertEqual(payload['stats']['body_overlap'], 0.0)
        self.assertGreater(payload['stats']['same_ratio'], payload['stats']['body_overlap'])
        self.assertEqual(payload['sections'][0]['section'] in {'5.4', '6.1', 'abstract'}, True)

    def test_build_rejects_missing_document(self):
        with self.assertRaises(ValueError):
            vd.build(OLD, 'not-a-document')

    def test_build_refuses_documents_without_blocks(self):
        with connect() as con:
            con.execute('INSERT OR IGNORE INTO documents(id,filename,sha256,title) '
                        'VALUES (?,?,?,?)', ('empty-doc', 'empty.pdf', 'e' * 64, 'Empty'))
        with self.assertRaises(ValueError):
            vd.build(OLD, 'empty-doc')


if __name__ == '__main__':
    unittest.main()

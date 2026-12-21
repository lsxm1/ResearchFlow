"""内文引用 ↔ 参考文献双向索引的测试。

"一键无损跳转"最怕的不是跳不过去，是**跳到错的地方还装作对了**。所以这一组
用例集中在"不许猜"：

1. 一条参考文献不是一块（整段 [1]…[40] 在一个块里）时必须按编号切开；
2. 正文引用了库里没有的编号时，那个编号不能变成可点；
3. 作者–年份制的论文不许把 [5] 猜成第五条文献；
4. 反查要指向**第一处**引用，不是随便一处。
"""
import os
import sys
import unittest
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))

from app import intext  # noqa: E402
from app.db import connect, init_db  # noqa: E402

DOC = 'it-a'


def reset():
    init_db()
    with connect() as con:
        con.execute('DELETE FROM blocks')
        con.execute('DELETE FROM documents')
        con.execute('INSERT INTO documents(id,filename,sha256,title,arxiv_id,version) '
                    'VALUES (?,?,?,?,?,1)',
                    (DOC, 'it.pdf', 'a' * 64, 'Attention Is All You Need', '1706.03762'))


def add_block(seq, text, kind='paragraph', page=1, ref_markers='[]', bbox='[]'):
    with connect() as con:
        con.execute('INSERT OR REPLACE INTO blocks(id,document_id,page,seq,kind,text,path,bbox,'
                    'ref_markers) VALUES (?,?,?,?,?,?,?,?,?)',
                    (f'{DOC}-{page}-{seq}', DOC, page, seq, kind, text, '[]', bbox, ref_markers))


BIB = ('[1] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. 2016. '
       '[2] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation. 2015. '
       '[3] Denny Britz et al. Massive exploration of neural machine translation. 2017.')


class SplitTest(unittest.TestCase):
    def setUp(self):
        reset()

    def test_one_reference_block_is_split_into_entries(self):
        # PDF 常把整段参考文献切成一个块，ref_target 只会是 1。必须按 [n] 再切。
        add_block(1, BIB, kind='reference', page=10)
        result = intext.index(DOC)
        self.assertEqual([entry['number'] for entry in result['entries']], [1, 2, 3])
        self.assertIn('Layer normalization', result['entries'][0]['text'])
        self.assertNotIn('[2]', result['entries'][0]['text'])

    def test_entry_keeps_its_physical_page(self):
        add_block(1, '[1] A paper. 2016. [2] Another paper. 2017.', kind='reference', page=12)
        result = intext.index(DOC)
        self.assertEqual({entry['page'] for entry in result['entries']}, {12})

    def test_author_year_bibliography_yields_no_entries(self):
        add_block(1, 'Vaswani, A. et al. Attention is all you need. 2017.', kind='reference')
        result = intext.index(DOC)
        self.assertEqual(result['entries'], [])
        self.assertIn('作者–年份制', result['note'])
        self.assertIn('比不跳更糟', result['note'])


class MarkerTest(unittest.TestCase):
    def setUp(self):
        reset()
        add_block(1, BIB, kind='reference', page=10)

    def test_ranges_are_expanded(self):
        add_block(2, 'Prior work [1–3] shows this.')
        result = intext.index(DOC)
        self.assertEqual(result['markers'][0]['numbers'], [1, 2, 3])

    def test_list_form_is_parsed(self):
        add_block(2, 'As shown before [1, 3].')
        result = intext.index(DOC)
        self.assertEqual(result['markers'][0]['numbers'], [1, 3])

    def test_unresolved_number_is_reported_not_guessed(self):
        add_block(2, 'We follow [9] exactly.')
        result = intext.index(DOC)
        self.assertIn(9, result['stats']['unresolved'])
        self.assertIn('不会做成可跳转', result['note'])

    def test_orphan_entries_are_reported(self):
        add_block(2, 'Only [1] is used here.')
        result = intext.index(DOC)
        self.assertEqual(result['stats']['orphan'], [2, 3])

    def test_impossible_number_is_ignored(self):
        # [256] 是序列长度，不是第二十六条参考文献。
        add_block(2, 'We truncate each sequence to [256] tokens.')
        result = intext.index(DOC)
        self.assertEqual(result['stats']['unresolved'], [])


class BackrefTest(unittest.TestCase):
    def setUp(self):
        reset()
        add_block(3, BIB, kind='reference', page=10)

    def test_backref_reports_count_and_first_position(self):
        add_block(1, 'First mention [2] here.')
        add_block(2, 'Second mention [2] again.')
        result = intext.index(DOC)
        entry = next(item for item in result['entries'] if item['number'] == 2)
        self.assertEqual(entry['cited'], 2)
        self.assertEqual(entry['first_citation']['block_id'], f'{DOC}-1-1')
        self.assertEqual(entry['first_citation']['page'], 1)

    def test_markers_are_grouped_by_number(self):
        add_block(1, 'Both [1] and [2].')
        result = intext.index(DOC)
        self.assertEqual(result['backrefs']['1'][0]['block_id'], f'{DOC}-1-1')
        self.assertEqual(result['backrefs']['2'][0]['page'], 1)


class PageTest(unittest.TestCase):
    def test_page_blocks_are_ordered_and_typed(self):
        reset()
        add_block(2, 'Second.')
        add_block(1, '1 Introduction', kind='heading')
        blocks = intext.page_blocks(DOC, 1)
        self.assertEqual([block['kind'] for block in blocks], ['heading', 'paragraph'])
        self.assertEqual(blocks[0]['text'], '1 Introduction')

    def test_page_blocks_pair_figure_with_its_caption(self):
        """接口层：图块带 caption、图注块带 figure_id，供结构阅读互跳。"""
        reset()
        add_block(1, '', kind='figure', bbox='[100, 100, 400, 260]')
        add_block(2, 'Figure 2: Encoder-decoder stack.', kind='caption', bbox='[100, 268, 400, 300]')
        blocks = intext.page_blocks(DOC, 1)
        figure, caption = blocks
        self.assertEqual(figure['caption']['id'], caption['id'])
        self.assertIn('Encoder-decoder stack', figure['caption']['text'])
        self.assertEqual(caption['figure_id'], figure['id'])


class FigureCaptionTest(unittest.TestCase):
    """图注 ↔ 图块的同页配对。错配比不配更糟，所以每条"不该配"的情形都要单独钉住。"""

    @staticmethod
    def block(id_, kind, text, bbox, page=1):
        return {'id': id_, 'page': page, 'seq': 0, 'kind': kind, 'text': text, 'bbox': bbox}

    def test_caption_below_figure_pairs_both_ways(self):
        fig = self.block('fig', 'figure', '', [100, 100, 400, 260])
        cap = self.block('cap', 'caption', 'Figure 1: The Transformer architecture.', [100, 270, 400, 300])
        intext.pair_figures_captions([fig, cap])
        self.assertEqual(fig['caption']['id'], 'cap')
        self.assertEqual(cap['figure_id'], 'fig')

    def test_caption_above_figure_also_pairs(self):
        cap = self.block('cap', 'caption', 'Fig. 3: Ablation results.', [100, 60, 400, 92])
        fig = self.block('fig', 'figure', '', [100, 100, 400, 260])
        intext.pair_figures_captions([fig, cap])
        self.assertEqual(fig['caption']['id'], 'cap')
        self.assertEqual(cap['figure_id'], 'fig')

    def test_table_caption_is_not_paired_to_a_figure(self):
        # "Table 3: hyperparameters" 与图无关：挂到最近的图上是错配。
        fig = self.block('fig', 'figure', '', [100, 100, 400, 260])
        cap = self.block('cap', 'caption', 'Table 3: Hyperparameters of the base model.', [100, 268, 400, 300])
        intext.pair_figures_captions([fig, cap])
        self.assertNotIn('caption', fig)
        self.assertNotIn('figure_id', cap)

    def test_nearest_caption_wins_when_two_figures_share_a_page(self):
        top = self.block('fig-top', 'figure', '', [100, 100, 400, 200])
        bottom = self.block('fig-bottom', 'figure', '', [100, 340, 400, 470])
        cap_top = self.block('cap-top', 'caption', 'Figure 1: Model overview.', [100, 208, 400, 236])
        cap_bottom = self.block('cap-bottom', 'caption', 'Figure 2: Training curves.', [100, 478, 400, 506])
        intext.pair_figures_captions([top, bottom, cap_top, cap_bottom])
        self.assertEqual(top['caption']['id'], 'cap-top')
        self.assertEqual(bottom['caption']['id'], 'cap-bottom')
        self.assertEqual(cap_top['figure_id'], 'fig-top')
        self.assertEqual(cap_bottom['figure_id'], 'fig-bottom')

    def test_caption_in_other_column_is_not_paired(self):
        # 双栏：左栏图、右栏文字列里恰好有 "Figure N" 的引用性描述，不能配。
        fig = self.block('fig', 'figure', '', [50, 100, 280, 260])
        cap = self.block('cap', 'caption', 'Figure 1 shows the same trend.', [320, 110, 540, 140])
        intext.pair_figures_captions([fig, cap])
        self.assertNotIn('caption', fig)

    def test_caption_too_far_away_is_not_paired(self):
        fig = self.block('fig', 'figure', '', [100, 100, 400, 200])
        cap = self.block('cap', 'caption', 'Figure 4: Appendix result.', [100, 600, 400, 630])
        intext.pair_figures_captions([fig, cap])
        self.assertNotIn('caption', fig)

    def test_cross_page_is_not_paired(self):
        fig = self.block('fig', 'figure', '', [100, 100, 400, 260], page=1)
        cap = self.block('cap', 'caption', 'Figure 1: Continued.', [100, 268, 400, 300], page=2)
        intext.pair_figures_captions([fig, cap])
        self.assertNotIn('caption', fig)

    def test_one_caption_goes_only_to_its_nearest_figure(self):
        near = self.block('fig-near', 'figure', '', [100, 100, 400, 250])
        far = self.block('fig-far', 'figure', '', [100, 20, 400, 70])
        cap = self.block('cap', 'caption', 'Figure 1: Block diagram.', [100, 258, 400, 288])
        intext.pair_figures_captions([near, far, cap])
        self.assertEqual(near['caption']['id'], 'cap')
        self.assertNotIn('caption', far)
        self.assertEqual(cap['figure_id'], 'fig-near')


if __name__ == '__main__':
    unittest.main()

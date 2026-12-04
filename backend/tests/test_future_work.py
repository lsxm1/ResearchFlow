"""Future Work 去重与"是否已被后续论文解决"的测试。

这一件最容易出的错不是"没查出来"，而是**查错**：把一篇论文里随便一句共用两个
词的话当成"它把这个方向做掉了"。所以下面每个用例都对应一条具体的错法：

1. 时间线只能来自 arXiv 编号，取不到不许猜；
2. v1/v7 说同一件事要去重成一个，但不能因此判"还开放"；
3. 共用两个常见词（sequences / size）不能当成解决证据 —— 这是真实文献上抓到的假阳性；
4. 真正做掉时的判定要能给出"哪一篇、第几页、共用哪个短语"；
5. 更晚的论文自己也把它列为未来工作时，必须判"还开放"而不是"已解决"；
6. 判不了就写判不了，并说明查过谁。
"""
import os
import sys
import unittest
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ['RF_DATA_DIR'] = str(ROOT / '.cache' / 'tests' / uuid4().hex)
os.environ['RF_MODEL_MODE'] = 'disabled'
os.environ['RF_MODEL_BASE_URL'] = ''
os.environ['RF_MODEL_NAME'] = ''
os.environ['RF_MODEL_API_KEY'] = ''

from app import future_work as fw  # noqa: E402
from app.db import connect, init_db  # noqa: E402

A, B, C = 'fw-a', 'fw-b', 'fw-c'


def reset():
    """每个用例从空库开始。

    这里必须清表：三个用例共用 A/B/C 三个 id，INSERT OR IGNORE 不会覆盖旧行，
    上一个用例的 chunk 会留在同一个 id 下，判定结果就串味了（实测 DedupTest 的
    旧句子会让 SolvedTest 判成"还开放"）。
    """
    init_db()
    with connect() as con:
        con.execute('DELETE FROM chunks')
        con.execute('DELETE FROM documents')
    fw.reset_cache()


def add_document(doc_id, title, arxiv_id, single=False):
    with connect() as con:
        con.execute('INSERT OR IGNORE INTO documents(id,filename,sha256,title,arxiv_id,version) '
                    'VALUES (?,?,?,?,?,1)',
                    (doc_id, f'{doc_id}.pdf', (doc_id[-1] * 64)[:64], title, arxiv_id))


def add_chunk(doc_id, page, text, kind='paragraph', section='5', seq=0):
    with connect() as con:
        con.execute('INSERT OR IGNORE INTO chunks(id,document_id,page,text,bbox,kind,section) '
                    'VALUES (?,?,?,?,?,?,?)',
                    (f'{doc_id}-{page}-{seq}', doc_id, page, text, '[]', kind, section))


def citer(doc_id, title, arxiv_id):
    return {doc_id: {'title': title, 'arxiv_id': arxiv_id, 'timeline': fw.timeline(arxiv_id),
                     'paper_key': fw._paper_key(doc_id, arxiv_id)}}


class TimelineTest(unittest.TestCase):
    """时间线只能从 arXiv 编号来，取不到返回 None。"""

    def test_new_style_id(self):
        self.assertEqual(fw.timeline('1706.03762')['label'], '2017-06')

    def test_version_suffix_is_ignored(self):
        self.assertEqual(fw.timeline('arXiv:1810.04805v2')['label'], '2018-10')

    def test_old_style_id(self):
        self.assertEqual(fw.timeline('cs/0601001')['label'], '2006-01')

    def test_missing_or_invalid_returns_none(self):
        for value in ('', None, 'no-id-here', '1700.12345'):
            self.assertIsNone(fw.timeline(value), value)


class TermsTest(unittest.TestCase):
    """断字要拼回，套话要丢掉，缩写要保住。"""

    def test_hyphenated_linebreak_is_rejoined(self):
        self.assertIn('especially', fw.terms('This is espe- cially true for long sequences.'))

    def test_stopwords_are_dropped(self):
        found = fw.terms('We propose a method for the task with our model.')
        self.assertFalse({'propose', 'method', 'task', 'model'} & found, found)

    def test_acronym_survives(self):
        self.assertIn('bert', fw.terms('We fine-tune BERT on the corpus.'))


class DedupTest(unittest.TestCase):
    """同一篇论文的 v1 与 v7 说同一件事，去重成一个。"""

    def setUp(self):
        reset()
        add_document(A, 'Sparse Attention for Long Documents', '1901.00001')
        add_document(C, 'Sparse Attention for Long Documents', '1901.00001')
        idea = ('We plan to extend sparse attention to the speech recognition domain so that '
                'long audio sequences are processed without chunking them into windows.')
        add_chunk(A, 9, idea, section='6')
        add_chunk(C, 9, idea, section='6')

    def test_same_idea_merges_across_versions(self):
        report = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                           {'id': C, 'title': 'A', 'arxiv_id': '1901.00001'}], {})
        self.assertEqual(len(report['ideas']), 1)
        self.assertEqual(report['summary']['raw'], 2)
        self.assertEqual(report['summary']['merged'], 1)
        self.assertEqual(report['ideas'][0]['duplicates'], 1)
        # 同一篇的两个版本互不构成"还开放"的证据。
        self.assertEqual(report['ideas'][0]['verdict'], 'unchecked')


class SolvedTest(unittest.TestCase):
    """后来者真的做了：要给出哪篇、第几页、共用哪个短语。"""

    def setUp(self):
        reset()
        add_document(A, 'Sparse Attention for Long Documents', '1901.00001')
        add_document(B, 'Speech Transformer', '2005.00002')
        add_chunk(A, 9, 'We plan to extend sparse attention to the speech recognition domain so that '
                        'long audio sequences are processed without chunking them into windows.',
                  section='6')
        add_chunk(B, 3, 'We apply sparse attention to speech recognition and reduce the word error '
                        'rate by twelve percent over the recurrent baseline.', section='3', seq=1)

    def test_claim_with_shared_phrase_counts_as_solved(self):
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '2005.00002')})['ideas'][0]
        self.assertEqual(idea['verdict'], 'solved')
        self.assertEqual(idea['solved_by'][0]['document_id'], B)
        self.assertEqual(idea['solved_by'][0]['page'], 3)
        self.assertIn('speech recognition', idea['solved_by'][0]['shared_phrases'])
        self.assertIn('引用了', idea['why'])

    def test_newer_paper_without_claim_is_not_solved(self):
        with connect() as con:
            con.execute("DELETE FROM chunks WHERE id=?", (f'{B}-3-1',))
        add_chunk(B, 4, 'We describe the training pipeline and the hardware used for every run.',
                  section='4', seq=2)
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '2005.00002')})['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertEqual([item['document_id'] for item in idea['examined']], [B])
        self.assertIn('没有证据不等于没解决', idea['why'])

    def test_earlier_paper_cannot_solve_later_idea(self):
        # B 的时间更早，即便正文里真有对应句，也不能判"已解决"。
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '1801.00002')})['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertEqual(idea['examined'], [])


class FalsePositiveTest(unittest.TestCase):
    """共用两个常见词不能当成"做掉了"——真实文献上抓到的假阳性。"""

    def test_batch_size_sentence_is_not_evidence(self):
        reset()
        add_document(A, 'Restricted Attention', '1901.00001')
        add_document(B, 'Notation Conventions', '2005.00002')
        add_chunk(A, 7, 'We plan to investigate restricted attention mechanisms that handle very '
                        'long sequences efficiently in both directions.', section='6')
        add_chunk(B, 3, 'We train with batch size of 256 sequences and hidden size of 768 on '
                        'eight GPUs for every configuration.', section='3', seq=1)
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '2005.00002')})['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertEqual(idea['solved_by'], [])

    def test_plan_sentence_is_not_evidence(self):
        # 对方说"我们打算做"不是"我们做了"。
        reset()
        add_document(A, 'Restricted Attention', '1901.00001')
        add_document(B, 'Follow-up', '2005.00002')
        add_chunk(A, 7, 'We plan to investigate restricted attention mechanisms that handle very '
                        'long sequences efficiently in both directions.', section='6')
        add_chunk(B, 2, 'In future work we will apply restricted attention to long sequences and '
                        'report the gains of that setting.', section='7', seq=1)
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '2005.00002')})['ideas'][0]
        self.assertNotEqual(idea['verdict'], 'solved')


class OpenTest(unittest.TestCase):
    """更晚的论文自己也把它列为未来工作 —— 直接证据是"还开放"。"""

    def test_later_mention_means_still_open(self):
        reset()
        add_document(A, 'Sparse Attention', '1901.00001')
        add_document(B, 'Speech Transformer', '2005.00002')
        add_chunk(A, 9, 'We plan to extend sparse attention to the speech recognition domain so that '
                        'long audio sequences are processed without chunking them into windows.',
                  section='6')
        add_chunk(B, 2, 'We apply sparse attention to speech recognition and reduce the word error '
                        'rate by twelve percent over the recurrent baseline.', section='3', seq=1)
        add_chunk(B, 8, 'We plan to extend sparse attention to the speech recognition domain of '
                        'streaming audio in future work.', section='7', seq=2)
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '2005.00002')})['ideas'][0]
        self.assertEqual(idea['verdict'], 'open')
        self.assertEqual(idea['still_open_in'][0]['document_id'], B)
        self.assertIn('自己也把这条列为未来工作', idea['why'])


class UncheckedTest(unittest.TestCase):
    """没有 arXiv 编号就没有时序，不判，并说明为什么。"""

    def test_no_timeline_is_reported_as_unchecked(self):
        reset()
        add_document(A, 'Local Report Without Identifier', None)
        add_chunk(A, 12, 'We plan to extend sparse attention to the speech recognition domain so '
                         'that long audio sequences are processed without chunking them.',
                  section='6')
        idea = fw.build([{'id': A, 'title': 'A', 'arxiv_id': None}], {})['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertIsNone(idea['timeline'])
        self.assertIn('没有时序', idea['why'])


class CitersTest(unittest.TestCase):
    """引用了 / 没引用 / 无法核对，三态不能合并。"""

    def test_successors_only_count_when_citation_is_confirmed(self):
        successors = [{'document_id': B, 'title': 'B', 'arxiv_id': '2005.00002', 'cites_target': True},
                      {'document_id': C, 'title': 'C', 'arxiv_id': '2006.00003', 'cites_target': None},
                      {'document_id': 'fw-d', 'title': 'D', 'arxiv_id': '2007.00004', 'cites_target': False}]
        citers = fw.citers_from_successors(A, successors)
        self.assertEqual(list(citers[A]), [B])

    def test_edges_map_to_citers(self):
        edges = [{'source': B, 'target': A, 'page': 11}]
        documents = [{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                     {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}]
        citers = fw.citers_from_edges(edges, documents)
        self.assertEqual(citers[A][B]['timeline']['label'], '2020-05')

    def test_self_loop_is_ignored(self):
        edges = [{'source': A, 'target': A, 'page': 1}]
        citers = fw.citers_from_edges(edges, [{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'}])
        self.assertEqual(citers, {})


if __name__ == '__main__':
    unittest.main()

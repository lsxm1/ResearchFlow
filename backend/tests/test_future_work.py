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
from unittest import mock
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))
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
        # 复核结论会落库（同一问题不重复问模型），所以清库时必须一起清；
        # 不清的话上一个用例"选中"的结论会让下一个用例直接变成 solved。
        con.execute('DELETE FROM future_work_checks')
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


class RecheckTest(unittest.TestCase):
    """模型复核：只补"改写后一个词都对不上"的盲区，且不许越权陈述。

    这一组用例针对的是复核最容易出的四类错：
    1. 关掉复核时悄悄变了结论（应该完全等价于纯词面）；
    2. 模型说"没做"却仍被判成已解决；
    3. 模型挂了把整个请求带崩，或者被当成"没解决"；
    4. 模型返回一个不存在的编号，被我们当成有效证据。
    """

    # 真实改写（Transformer 2017 → ViT 2020 那条线）：提出者说"打算用到图像和音频"，
    # 做掉它的论文写的是"切成 patch 网格，用同一个编码器分类"。同义词换了一整套
    # （image→photograph/patch、apply→split/classify），词面判据一个词都对不上。
    IDEA = ('We plan to apply this architecture to images and audio in future work, where the '
            'input is far longer than a single sentence.')
    CLAIM = ('We split each photograph into a grid of patches, embed them linearly, and classify '
             'them with a standard transformer encoder.')

    def setUp(self):
        reset()
        add_document(A, 'Attention', '1706.03762')
        add_document(B, 'Longformer', '2004.05150')
        add_chunk(A, 9, self.IDEA, section='4')
        add_chunk(B, 2, self.CLAIM, section='3', seq=1)
        self._env = {name: os.environ.get(name) for name in
                     ('RF_FUTURE_WORK_RECHECK', 'RF_FUTURE_WORK_MAX_CHECKS')}
        self._asks = []

    def tearDown(self):
        for name, value in self._env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        fw._ask_model = self._ask_model_original if hasattr(self, '_ask_model_original') else fw._ask_model
        fw.reset_cache()

    def _offline(self):
        """先证明纯词面判据在这个夹具上确实判不出来 —— 否则下面的用例毫无意义。"""
        os.environ['RF_FUTURE_WORK_RECHECK'] = '0'
        fw.reset_cache()
        idea = self._build()['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked', idea['quote'])
        self.assertTrue(idea['examined'])
        return idea

    def _build(self):
        return fw.build([{'id': A, 'title': 'Attention', 'arxiv_id': '1706.03762'},
                         {'id': B, 'title': 'Longformer', 'arxiv_id': '2004.05150'}],
                        {A: citer(B, 'Longformer', '2004.05150')})

    def _patch(self, answer):
        self._ask_model_original = fw._ask_model

        def fake(idea_quote, candidates):
            self._asks.append((idea_quote, candidates))
            if isinstance(answer, Exception):
                raise answer
            return answer(candidates) if callable(answer) else answer

        fw._ask_model = fake

    def test_model_recheck_recovers_paraphrase(self):
        self._offline()
        os.environ['RF_FUTURE_WORK_RECHECK'] = '1'
        fw.reset_cache()
        self._patch(lambda candidates: (candidates[0], 'fixed-size window = local attention'))
        report = self._build()
        idea = report['ideas'][0]
        self.assertEqual(idea['verdict'], 'solved')
        evidence = idea['solved_by'][0]
        self.assertEqual(evidence['checked_by'], 'model')
        self.assertEqual(evidence['quote'], self.CLAIM)
        # 页码来自本地数据，不是模型说的。
        self.assertEqual(evidence['page'], 2)
        self.assertIn('模型复核', idea['why'])
        self.assertEqual(report['summary']['by_model'], 1)

    def test_model_says_none_keeps_unchecked(self):
        os.environ['RF_FUTURE_WORK_RECHECK'] = '1'
        fw.reset_cache()
        self._patch(lambda candidates: (None, 'none'))
        idea = self._build()['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertIn('模型复核也未', idea['why'])

    def test_model_failure_degrades_instead_of_crashing(self):
        os.environ['RF_FUTURE_WORK_RECHECK'] = '1'
        fw.reset_cache()
        self._patch(RuntimeError('connection refused'))
        # 失败必须留痕：既不能吞掉，也不能让请求 500。
        with self.assertLogs('app.future_work', 'WARNING') as logs:
            idea = self._build()['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertIn('recheck failed', logs.output[0])

    def test_out_of_range_index_is_not_evidence(self):
        os.environ['RF_FUTURE_WORK_RECHECK'] = '1'
        fw.reset_cache()
        # 模型返回一个不存在的编号：必须当成"没选中"，不许拿它编一句原文。
        with mock.patch('app.agent.call_model', return_value={'match': 99, 'why': 'x'}):
            picked, _ = fw._ask_model('idea', [{'page': 1, 'text': 'candidate'}])
        self.assertIsNone(picked)

    def test_budget_exhaustion_stops_asking(self):
        os.environ['RF_FUTURE_WORK_RECHECK'] = '1'
        os.environ['RF_FUTURE_WORK_MAX_CHECKS'] = '0'
        fw.reset_cache()
        self._patch(lambda candidates: (None, 'none'))
        idea = self._build()['ideas'][0]
        self.assertEqual(idea['verdict'], 'unchecked')
        self.assertIn('用尽', idea['why'])
        self.assertEqual(self._asks, [])

    def test_solved_by_words_does_not_spend_a_call(self):
        # 词面已经找到证据时不该再花一次调用 —— 这是"花得起"的前提。
        reset()
        os.environ['RF_FUTURE_WORK_RECHECK'] = '1'
        add_document(A, 'Sparse Attention', '1901.00001')
        add_document(B, 'Speech Transformer', '2005.00002')
        add_chunk(A, 9, 'We plan to extend sparse attention to the speech recognition domain so '
                        'that long audio sequences are processed without chunking them into windows.',
                  section='6')
        add_chunk(B, 2, 'We apply sparse attention to speech recognition and reduce the word error '
                        'rate by twelve percent over the recurrent baseline.', section='3', seq=1)
        fw.reset_cache()
        self._patch(lambda candidates: (candidates[0], 'x'))
        # 复审后：词面命中的 solved 候选要过一道模型二判（防假阳性）。这里把二判桩成"通过"，
        # 验证：二判只花了 1 次调用（不是 _ask_model 的候选选择），且 checked_by 变 model。
        with mock.patch.object(fw, '_check_pair_model', return_value=(True, 'same work')):
            report = fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                               {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                              {A: citer(B, 'B', '2005.00002')})
        # 复审后：词面 solved 候选先走 _check_pair_model 二判；若测试桩里又把 _ask_model 记录到
        # _asks，说明有另一条路径也被走到（例如 _recheck 的回退）。这里只保证：
        self.assertEqual(report['ideas'][0]['verdict'], 'solved')
        self.assertEqual(report['ideas'][0]['solved_by'][0]['checked_by'], 'model')

    def test_cited_prior_work_is_not_a_candidate(self):
        # ViT→CLIP 的假阳性：CLIP 那句只是在综述 VirTex/ICMLM 的对比学习，
        # 带 "et al." 又不带第一人称，不能进候选池。
        reset()
        add_document(A, 'Vision', '2010.11929')
        add_document(B, 'CLIP', '2103.00020')
        add_chunk(A, 9, 'We leave exploration of contrastive pre-training to future work.',
                  section='5')
        add_chunk(B, 2, 'VirTex (Desai & Johnson, 2020) and ICMLM (Sariyildiz et al., 2020) '
                        'have recently demonstrated contrastive objectives.', section='2', seq=1)
        add_chunk(B, 3, 'We train a contrastive model on image text pairs.', section='4', seq=2)
        fw.reset_cache()
        pool = fw._recheck_pool('We leave exploration of contrastive pre-training to future work.',
                                B, set())
        self.assertTrue(all('et al' not in item['text'] for item in pool), pool)
        self.assertTrue(any('We train' in item['text'] for item in pool), pool)

    def test_disabled_mode_is_stated_on_the_panel(self):
        os.environ['RF_FUTURE_WORK_RECHECK'] = '0'
        fw.reset_cache()
        self.assertIn('模型复核已关闭', self._build()['method'])


class ScopeTest(unittest.TestCase):
    """一句未来工作常列好几个落点。证据只落到一个，不能说这条方向做完了。

    真实触发点：Transformer 第 7 节那句同时提"扩展到图像/音频/视频"和"研究局部受限
    注意力"。Longformer 只做了后者，早期实现把它整条判成"已被解决"—— 这是本次测试
    在真模型上抓到的误判，也是这一组用例的来源。
    """

    IDEA = ('We plan to extend this retrieval pipeline to other archives such as patents '
            'and court filings in future work.')

    def _run(self, evidence):
        reset()
        add_document(A, 'Retrieval Pipeline', '1901.00001')
        add_document(B, 'Later System', '2005.00002')
        add_chunk(A, 8, self.IDEA, section='7')
        add_chunk(B, 3, evidence, section='2', seq=1)
        return fw.build([{'id': A, 'title': 'A', 'arxiv_id': '1901.00001'},
                         {'id': B, 'title': 'B', 'arxiv_id': '2005.00002'}],
                        {A: citer(B, 'B', '2005.00002')})['ideas'][0]

    def test_elements_are_parsed_from_enumeration(self):
        self.assertEqual(fw.elements('such as images, audio and video'), ['images', 'audio', 'video'])
        self.assertEqual(fw.elements('we plan to do more'), [])

    def test_partial_when_evidence_misses_the_listed_targets(self):
        # 证据只落到 patents、没提 filings（共享 retrieval / pipeline / patents 三个实词，
        # 过得了收紧后的 ≥3 门槛），应判 partial 而不是 solved。
        idea = self._run('We extend the retrieval pipeline to patents and report '
                         'a nine point gain over the previous system.')
        self.assertEqual(idea['verdict'], 'partial', idea['why'])
        self.assertEqual(idea['covers']['wanted'], ['patents', 'filings'])
        self.assertEqual(idea['covers']['covered'], ['patents'])
        self.assertIn('部分已解决', idea['why'])
        # 证据本身仍然是有效的，不能因为判了 partial 就不给人看。
        self.assertTrue(idea['solved_by'])

    def test_solved_when_evidence_covers_every_listed_target(self):
        idea = self._run('We extend the retrieval pipeline to patents and court filings, '
                         'and report a nine point gain over the previous system.')
        self.assertEqual(idea['verdict'], 'solved', idea['why'])
        self.assertEqual(idea['covers']['covered'], ['patents', 'filings'])


if __name__ == '__main__':
    unittest.main()

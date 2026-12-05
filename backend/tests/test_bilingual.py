"""中英对照阅读的测试。

要守住的边界：
1. 两侧共用 block_id，段数与块数一致——对齐不能依赖译文长度；
2. 原文变过（换版本/重新解析）的旧译文必须判为待译，不能冒充新译文；
3. 译文的数字校验与语种校验要能把"漏数字"和"照抄原文"挡在界面上；
4. 批量翻译条数对不上时必须折半重试，绝不把错位的译文写进库。
"""
import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))
os.environ['RF_MODEL_MODE'] = 'disabled'
# 模型地址和模型名也清空：单元测试绝不能因为 .env 里有真 key 就偷偷调付费接口。
os.environ['RF_MODEL_BASE_URL'] = ''
os.environ['RF_MODEL_NAME'] = ''
os.environ['RF_MODEL_API_KEY'] = ''

from app import bilingual  # noqa: E402
from app.db import connect, init_db  # noqa: E402

DOC = 'doc-aligned'


def block(block_id, page, seq, kind, text, bbox='[0,0,100,50]', latex=None):
    return (block_id, DOC, page, seq, kind, text, latex, bbox)


def seed():
    init_db()
    with connect() as con:
        con.execute('INSERT OR IGNORE INTO documents(id,filename,sha256,title) VALUES (?,?,?,?)',
                    (DOC, 'bert.pdf', 'a' * 64, 'BERT'))
        con.executemany(
            'INSERT OR IGNORE INTO blocks(id,document_id,page,seq,kind,text,latex,bbox,ref_markers) '
            'VALUES (?,?,?,?,?,?,?,?,?)',
            [(*row, '[]') for row in [
                block('b1', 1, 1, 'title', 'BERT: Pre-training of Deep Bidirectional Transformers'),
                block('b2', 1, 2, 'footer', 'arXiv:1810.04805v2  [cs.CL]  24 May 2019'),
                block('b3', 1, 3, 'heading', 'Abstract'),
                block('b4', 1, 4, 'paragraph', 'We introduce BERT-Base with 110M parameters.'),
                block('b5', 1, 5, 'formula', '', latex='\\sqrt{d_k}'),
                block('b6', 1, 6, 'figure', ''),
                block('b7', 1, 7, 'reference', '[1] Vaswani et al. Attention is all you need.'),
            ]])


class SegmentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed()

    def test_footer_is_not_a_reading_unit(self):
        payload = bilingual.segments(DOC, 1, 1)
        self.assertNotIn('b2', [item['id'] for item in payload['segments']])

    def test_alignment_is_identity_on_block_id(self):
        """两侧段数恒等：对齐靠 id，不靠译文长度，所以没有任何相似度匹配。"""
        payload = bilingual.segments(DOC, 1, 1)
        ids = [item['id'] for item in payload['segments']]
        self.assertEqual(ids, ['b1', 'b3', 'b4', 'b5', 'b6', 'b7'])
        self.assertEqual(payload['stats']['blocks'], len(ids))

    def test_symbol_and_bibliography_blocks_keep_source(self):
        payload = {item['id']: item for item in bilingual.segments(DOC, 1, 1)['segments']}
        self.assertEqual(payload['b5']['state'], 'echo')
        self.assertEqual(payload['b7']['state'], 'echo')
        self.assertEqual(payload['b4']['state'], 'pending')
        self.assertTrue(payload['b4']['translation'] is None)

    def test_figure_block_survives_with_its_bbox(self):
        """图块没有文字，但必须留在对照流里，否则左右两侧会从这里开始错位。"""
        segment = {item['id']: item for item in bilingual.segments(DOC, 1, 1)['segments']}['b6']
        self.assertTrue(segment['visual'])
        self.assertEqual(segment['bbox'], [0, 0, 100, 50])

    def test_stale_translation_is_not_shown(self):
        with connect() as con:
            con.execute('INSERT OR REPLACE INTO block_translations'
                        '(document_id,block_id,language,source_hash,text,warning,model) VALUES (?,?,?,?,?,?,?)',
                        (DOC, 'b4', 'Chinese', bilingual.checksum('旧版本的原文'), '旧译文', None, 'test'))
        segment = {item['id']: item for item in bilingual.segments(DOC, 1, 1)['segments']}['b4']
        self.assertEqual(segment['state'], 'pending')
        self.assertIsNone(segment['translation'])

    def test_fresh_translation_is_shown(self):
        text = 'We introduce BERT-Base with 110M parameters.'
        with connect() as con:
            con.execute('INSERT OR REPLACE INTO block_translations'
                        '(document_id,block_id,language,source_hash,text,warning,model) VALUES (?,?,?,?,?,?,?)',
                        (DOC, 'b4', 'Chinese', bilingual.checksum(text), '我们提出含 110M 参数的 BERT-Base。', None, 'test'))
        segment = {item['id']: item for item in bilingual.segments(DOC, 1, 1)['segments']}['b4']
        self.assertEqual(segment['state'], 'translated')
        self.assertEqual(segment['translation'], '我们提出含 110M 参数的 BERT-Base。')


class GuardTest(unittest.TestCase):
    def test_copied_source_is_not_an_error(self):
        """作者名、机构、邮箱这类内容模型会原样返回——那不是失败，是本来就不该翻。"""
        self.assertEqual(bilingual._warnings('Ashish Vaswani, Google Brain', 'Ashish Vaswani, Google Brain', 'Chinese'),
                         'same_as_source')

    def test_non_chinese_output_is_flagged(self):
        """真去翻了却翻成英文（或把术语堆回英文），读者会以为自己在读中文。"""
        self.assertEqual(bilingual._warnings('We introduce BERT.', 'Introducing BERT.', 'Chinese'),
                         'not_translated')

    def test_dropped_number_is_flagged(self):
        self.assertEqual(bilingual._warnings('BERT-Base uses 16 TPU chips.', 'BERT-Base 使用 TPU 芯片。'),
                         'numbers:16')

    def test_kept_number_passes(self):
        self.assertIsNone(bilingual._warnings('BERT-Base uses 16 TPU chips.', 'BERT-Base 使用 16 块 TPU 芯片。'))

    def test_empty_translation_is_flagged(self):
        self.assertEqual(bilingual._warnings('anything', '   '), 'empty')

    def test_english_target_uses_latin_check(self):
        self.assertEqual(bilingual._warnings('使用 16 块芯片', '这些芯片有十六块', 'English'), 'not_translated')
        self.assertIsNone(bilingual._warnings('使用 16 块芯片', 'uses 16 chips', 'English'))

    def test_translatable_policy(self):
        self.assertTrue(bilingual.translatable('paragraph', 'text'))
        self.assertFalse(bilingual.translatable('paragraph', '   '))
        self.assertFalse(bilingual.translatable('reference', '[1] Vaswani et al.'))
        self.assertFalse(bilingual.translatable('footer', 'arXiv:1810'))


class BatchTest(unittest.TestCase):
    def items(self):
        return [{'id': 'b4', 'text': 'We introduce BERT-Base with 110M parameters.',
                 'page': 1, 'seq': 4},
                {'id': 'b3', 'text': 'Abstract', 'page': 1, 'seq': 3}]

    def test_batch_is_split_when_item_count_disagrees(self):
        """长批次漏条时折半重试；只要单条能成，就不能整批放弃。"""
        calls = []

        def fake(system, content, **kwargs):
            payload = json.loads(content)
            calls.append(len(payload['items']))
            if len(payload['items']) > 1:
                return json.dumps({'items': [{'id': 1, 'zh': '只译了一条'}]}), 'stop'
            return json.dumps({'items': [{'id': 1, 'zh': f'译文{len(calls)}'}]}), 'stop'

        with patch.object(bilingual.agent, 'chat_completion', side_effect=fake):
            result = bilingual._translate(self.items(), 'Chinese')
        self.assertEqual(len(result), 2)
        self.assertEqual(calls.count(2), 1)
        self.assertEqual(calls.count(1), 2)

    def test_truncated_output_is_treated_as_failure(self):
        with patch.object(bilingual.agent, 'chat_completion',
                          return_value=('{"items":[{"id":1,', 'length')) as mocked:
            result = bilingual._translate([self.items()[0]], 'Chinese')
            self.assertEqual(result, {})
            self.assertEqual(mocked.call_count, 1)

    def test_translate_pending_writes_and_reports(self):
        seed()
        # 模型未配置时不写库、不假装在翻，但也不报错——同步滚动本来就不依赖译文。
        self.assertEqual(bilingual.translate_pending(DOC, 1, 1)['translated'], 0)

        def fake(system, content, **kwargs):
            payload = json.loads(content)
            items = [{'id': index + 1, 'zh': '中文译文 ' + ' '.join(re.findall(r'\d+', item['text']))}
                     for index, item in enumerate(payload['items'])]
            return json.dumps({'items': items}), 'stop'

        with patch.object(bilingual, 'model_ready', return_value=True), \
             patch.object(bilingual.agent, 'chat_completion', side_effect=fake):
            result = bilingual.translate_pending(DOC, 1, 1)
        self.assertEqual(result['translated'], 2)  # 标题走原样保留，剩小节标题与正文两块
        self.assertEqual(result['remaining'], 0)
        segment = {item['id']: item for item in bilingual.segments(DOC, 1, 1)['segments']}['b4']
        self.assertEqual(segment['state'], 'translated')
        self.assertIn('110', segment['translation'])


if __name__ == '__main__':
    unittest.main()

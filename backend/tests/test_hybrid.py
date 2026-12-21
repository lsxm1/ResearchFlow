"""混合检索融合逻辑的测试（不依赖真实语料）。

要证明三件事：
1. 两路都靠前的段落排在只有一路靠前的段落之前（RRF 的核心性质）；
2. 稠密通道独有召回的段落能进入结果，元数据补齐而不是丢弃；
3. 稠密索引建不起来时**退回纯 BM25 并如实标注**，不假装是混合结果。
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
# 与其他测试文件一致：app.config 在首次 import 时固化 DATA，隔离目录必须在 import app 之前设好。
# 不设的话，向量落盘缓存会写进仓库的 data/embeddings，测试之间还会互相覆盖同一个摘要文件。
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))

from app import retrieval, vectors  # noqa: E402


def item(chunk_id, page=1):
    return {'id': chunk_id, 'document_id': 'd1', 'title': 't', 'filename': 'f.pdf',
            'page': page, 'text': f'text of {chunk_id}', 'bbox': [], 'score': 1.0,
            'source': 'native', 'file_url': '/x#page=1', 'block_id': chunk_id,
            'section': '1', 'kind': 'paragraph'}


class HybridFusionTest(unittest.TestCase):
    def test_shared_item_wins(self):
        """c 稀疏第 3、稠密第 1，总分应超过只在稀疏排第 1 的 b。

        注意 a（稀疏第 2、稠密第 2）会排在 c 前面——两路都稳定靠前本来就是 RRF 想要的，
        所以这里让稠密第二项只出现在稠密里，避免和 c 混淆。
        """
        lexical = [item('b'), item('a'), item('c')]
        dense = [('c', 0.9), ('e', 0.5)]
        with patch.object(retrieval, 'retrieve', return_value=lexical), \
                patch.object(vectors, 'search', return_value=dense), \
                patch.object(retrieval, 'fetch_chunks', return_value={'e': item('e')}):
            out = retrieval.retrieve_hybrid('q', ['d1'], limit=4)
        self.assertEqual(out[0]['id'], 'c')
        self.assertTrue(all(row['channels'] == 'hybrid' for row in out))

    def test_dense_only_hit_is_kept(self):
        """d 只有稠密通道召回，必须出现在结果里——否则混合只是摆设。"""
        lexical = [item('a'), item('b')]
        dense = [('a', 0.8), ('d', 0.7)]
        with patch.object(retrieval, 'retrieve', return_value=lexical), \
                patch.object(vectors, 'search', return_value=dense), \
                patch.object(retrieval, 'fetch_chunks', return_value={'d': item('d', page=9)}):
            out = retrieval.retrieve_hybrid('q', ['d1'], limit=3)
        ids = [row['id'] for row in out]
        self.assertIn('d', ids)
        self.assertEqual(next(row for row in out if row['id'] == 'd')['page'], 9)

    def test_falls_back_and_labels_sparse(self):
        """建不起稠密索引时，不能把纯 BM25 结果标成 hybrid。"""
        lexical = [item('a')]
        with patch.object(retrieval, 'retrieve', return_value=lexical), \
                patch.object(vectors, 'search', return_value=[]):
            out = retrieval.retrieve_hybrid('q', ['d1'], limit=3)
        self.assertEqual(out[0]['channels'], 'sparse')
        self.assertEqual(len(out), 1)

    def test_max_page_filters_dense_extras(self):
        lexical = [item('a', page=2)]
        dense = [('a', 0.8), ('d', 0.7)]
        with patch.object(retrieval, 'retrieve', return_value=lexical), \
                patch.object(vectors, 'search', return_value=dense), \
                patch.object(retrieval, 'fetch_chunks', return_value={'d': item('d', page=9)}):
            out = retrieval.retrieve_hybrid('q', ['d1'], limit=3, max_page=3)
        self.assertEqual([row['id'] for row in out], ['a'])


class DenseIndexTest(unittest.TestCase):
    def test_short_corpus_returns_none(self):
        with patch.object(vectors, '_count', return_value=2):
            self.assertIsNone(vectors.index(['d1']))

    def test_embed_is_normalised(self):
        """余弦排序依赖单位向量；没归一化会让长段落天然占优。"""
        import numpy as np
        built = {'vocab': {'gpu': 0, 'tpu': 1, 'hardware': 2},
                 'idf': np.array([2.0, 2.0, 1.5], dtype=np.float32),
                 'projection': np.eye(3, dtype=np.float32)}
        vec = vectors.embed(built, 'gpu hardware')
        self.assertIsNotNone(vec)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_embed_unknown_terms(self):
        import numpy as np
        built = {'vocab': {'gpu': 0}, 'idf': np.array([1.0], dtype=np.float32),
                 'projection': np.eye(1, dtype=np.float32)}
        self.assertIsNone(vectors.embed(built, 'completely unseen words'))


class NeuralBackendTest(unittest.TestCase):
    """语义后端（bge-small ONNX）接入后的分支：用假的 encode 验切换与落盘，不需要真模型。"""

    def setUp(self):
        vectors._CACHE.clear()
        # 每个用例一个独立的向量缓存目录：否则"写 eye 矩阵"的用例会覆盖掉
        # "行 3 用最后一维"那个用例的同摘要缓存（同一批 rows + 同一签名 → 同一个文件）。
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = patch.object(vectors, 'EMBED_DIR', Path(tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        vectors._CACHE.clear()

    @staticmethod
    def fake_rows(count=10):
        return [{'id': f'c{i:02d}', 'document_id': 'd1', 'page': 1, 'text': f'chunk {i}',
                 'bbox': '[]', 'block_id': None, 'section': None, 'kind': None,
                 'title': 't', 'filename': 'f.pdf', 'source': 'native'} for i in range(count)]

    def test_neural_backend_is_used_and_query_matches_its_row(self):
        import numpy as np
        rows = self.fake_rows()
        dim = 384   # 与 bge-small 实际维度一致，缓存校验才认
        matrix = np.zeros((len(rows), dim), dtype=np.float32)
        matrix[:, 0] = 1.0             # 每行都是单位向量；第 3 行用最后一维
        matrix[3] = 0.0
        matrix[3, dim - 1] = 1.0
        calls = []

        def fake_encode(texts):
            calls.append(len(texts))
            if len(texts) == len(rows):
                return matrix
            return np.array([[1.0 if i == dim - 1 else 0.0 for i in range(dim)]], dtype=np.float32)

        with patch.object(vectors.semantic, 'available', return_value=True), \
                patch.object(vectors.semantic, 'signature', return_value='fake:test:384'), \
                patch.object(vectors.semantic, 'encode', side_effect=fake_encode), \
                patch.object(vectors, '_count', return_value=len(rows)), \
                patch.object(vectors, '_rows', return_value=rows):
            built = vectors.index(['d1'])
            self.assertEqual(built['backend'], 'neural')
            calls_before = len(calls)
            hits = vectors.search('which chunk?', ['d1'], limit=2)
        self.assertEqual(hits[0][0], rows[3]['id'])
        self.assertFalse(any(n == len(rows) for n in calls[calls_before:]),
                         '搜索应命中进程缓存，不应把整批 chunk 重新编码')

    def test_neural_build_falls_back_to_lsa_when_encode_fails(self):
        rows = self.fake_rows()
        with patch.object(vectors.semantic, 'available', return_value=True), \
                patch.object(vectors.semantic, 'signature', return_value='fake:test:384'), \
                patch.object(vectors.semantic, 'encode', return_value=None), \
                patch.object(vectors, '_load_vectors', return_value=None), \
                patch.object(vectors, '_count', return_value=len(rows)), \
                patch.object(vectors, '_rows', return_value=rows):
            built = vectors.index(['d1'])
        self.assertIsNotNone(built)
        self.assertEqual(built['backend'], 'lsa')

    def test_vectors_are_cached_to_disk_and_reloaded(self):
        import numpy as np
        rows = self.fake_rows()
        matrix = np.eye(len(rows), 384, dtype=np.float32)
        with patch.object(vectors.semantic, 'available', return_value=True), \
                patch.object(vectors.semantic, 'signature', return_value='fake:test:384'):
            digest = vectors._text_digest(rows)
            vectors._save_vectors(digest, matrix)
            loaded = vectors._load_vectors(digest, len(rows))
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape, (len(rows), 384))
        self.assertTrue(np.allclose(loaded, matrix))
        # 摘要必须对正文敏感：改一个字就换缓存键
        changed = [dict(row) for row in rows]
        changed[0]['text'] = 'changed'
        self.assertNotEqual(digest, vectors._text_digest(changed))


if __name__ == '__main__':
    unittest.main()

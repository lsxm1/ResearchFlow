"""混合检索融合逻辑的测试（不依赖真实语料）。

要证明三件事：
1. 两路都靠前的段落排在只有一路靠前的段落之前（RRF 的核心性质）；
2. 稠密通道独有召回的段落能进入结果，元数据补齐而不是丢弃；
3. 稠密索引建不起来时**退回纯 BM25 并如实标注**，不假装是混合结果。
"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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


if __name__ == '__main__':
    unittest.main()

"""外部元数据工具的离线测试：不联网，用假响应验证"选对了才给、选错就不给"。"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

os.environ.setdefault('RF_DATA_DIR', str(Path(__file__).resolve().parents[2] / '.cache' / 'tests' / uuid4().hex))
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import scholar  # noqa: E402


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise scholar.httpx.HTTPStatusError('boom', request=None, response=None)

    def json(self):
        return self._payload


class FakeClient:
    """按 URL 分发的假 client，记录被调用了几次。"""

    def __init__(self, openalex=None, semantic=None, crossref=None, fail=()):
        self.openalex = openalex
        self.semantic = semantic
        self.crossref = crossref
        self.fail = set(fail)
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, params=None):
        if 'semanticscholar' in url:
            name = 'semantic'
        elif 'openalex' in url:
            name = 'openalex'
        else:
            name = 'crossref'
        self.calls.append((name, params))
        if name in self.fail:
            raise scholar.httpx.ConnectError('offline')
        payload = {'openalex': self.openalex, 'semantic': self.semantic, 'crossref': self.crossref}[name]
        return FakeResponse(payload)


def openalex_payload(*titles, cited=100):
    return {'results': [
        {'display_name': title, 'publication_year': 2017, 'doi': 'https://doi.org/10.1/x',
         'cited_by_count': cited, 'referenced_works_count': 40,
         'primary_location': {'source': {'display_name': 'NeurIPS'}},
         'open_access': {'oa_url': 'https://example.org/p.pdf'},
         'authorships': [{'author': {'display_name': 'A. Vaswani'}}]}
        for title in titles
    ]}


def crossref_payload(title, cited=42):
    return {'message': {'items': [
        {'title': [title], 'DOI': '10.1/y', 'is-referenced-by-count': cited,
         'container-title': ['NIPS'], 'author': [{'given': 'Ashish', 'family': 'Vaswani'}],
         'issued': {'date-parts': [[2017]]}}
    ]}}


def semantic_payload(title, cited=1000, influential=300):
    return {'data': [
        {'title': title, 'year': 2017, 'venue': 'NeurIPS',
         'citationCount': cited, 'influentialCitationCount': influential,
         'externalIds': {'DOI': '10.1/z', 'ArXiv': '1706.03762'},
         'openAccessPdf': {'url': 'https://example.org/s2.pdf'},
         'authors': [{'name': 'A. Vaswani'}]}
    ]}


class ScholarTests(unittest.TestCase):
    def test_exact_title_match_returns_metrics(self):
        client = FakeClient(openalex=openalex_payload('Attention Is All You Need'))
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need')
        self.assertIsNone(result['degraded'])
        self.assertEqual(result['metadata']['cited_by'], 100)
        self.assertEqual(result['metadata']['source'], 'openalex')
        self.assertEqual(result['metadata']['matched_by'], 'title')

    def test_unrelated_candidate_is_rejected_not_reused(self):
        """外部库返回同领域别的论文时，绝不能把它的被引数安到目标论文头上。"""
        client = FakeClient(openalex=openalex_payload('BERT: Pre-training of Deep Bidirectional Transformers',
                                                      'Attention Is All You Need'),
                            crossref=crossref_payload('A Survey of Convolutional Networks'))
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need')
        # 候选里有一条完全匹配，应选中它，而不是第一条
        self.assertEqual(result['metadata']['title'], 'Attention Is All You Need')

    def test_no_close_match_reports_degraded_instead_of_guessing(self):
        client = FakeClient(openalex=openalex_payload('Graph Neural Networks for Molecules'),
                            crossref=crossref_payload('Protein Folding with Transformers'))
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need')
        self.assertIsNone(result['metadata'])
        self.assertIn('没有足够接近的标题匹配', result['degraded'])

    def test_openalex_failure_falls_back_to_crossref(self):
        client = FakeClient(openalex=None, crossref=crossref_payload('Attention Is All You Need'), fail={'openalex'})
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need')
        self.assertEqual(result['metadata']['source'], 'crossref')
        self.assertEqual(result['metadata']['cited_by'], 42)
        # 三源顺序：OpenAlex → Semantic Scholar → Crossref
        self.assertEqual([name for name, _ in client.calls], ['openalex', 'semantic', 'crossref'])

    def test_semantic_scholar_supplies_influential_citation_count(self):
        """高影响力引用只有 Semantic Scholar 提供，它是"含金量"唯一可量化的信号。"""
        client = FakeClient(openalex={'results': []},
                            semantic=semantic_payload('Attention Is All You Need'))
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need')
        self.assertEqual(result['metadata']['source'], 'semanticscholar')
        self.assertEqual(result['metadata']['cited_by'], 1000)
        self.assertEqual(result['metadata']['influential'], 300)
        self.assertIn('高影响力引用 300 次', scholar.describe(result['metadata']))

    def test_semantic_scholar_rate_limit_falls_through_to_crossref(self):
        """免密钥调用会被限流。429 不能变成任务失败，只能降级。"""
        client = FakeClient(openalex={'results': []}, fail={'semantic'},
                            crossref=crossref_payload('Attention Is All You Need'))
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need')
        self.assertEqual(result['metadata']['source'], 'crossref')
        self.assertIsNone(result['degraded'])

    def test_both_sources_down_says_so_without_numbers(self):
        client = FakeClient(fail={'openalex', 'crossref'})
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Anything')
        self.assertIsNone(result['metadata'])
        self.assertIn('openalex', result['degraded'])
        self.assertIn('crossref', result['degraded'])

    def test_arxiv_only_query_never_returns_a_stranger(self):
        """只有 arXiv 编号、没有标题时，最危险的失败是"随便返回第一条"。

        实测撞过：查 1706.03762 返回了《98/03762 Hydrogen production from wastes》
        （Crossref 按编号片段匹配到的氢能论文），而 degraded 是 None——工具在没有任何
        依据的情况下宣称查到了。错数据比查不到严重得多。
        """
        stranger = {'results': [{
            'display_name': '98/03762 Hydrogen production from wastes',
            'publication_year': 1998, 'doi': 'https://doi.org/10.1016/s0140-6701(98)93757-2',
            'cited_by_count': 0, 'referenced_works_count': 0,
            'primary_location': {'source': {'display_name': 'Fuel and Energy Abstracts'}},
            'open_access': {}, 'authorships': [], 'locations': [],
        }]}
        client = FakeClient(openalex=stranger)
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(arxiv_id='1706.03762')
        self.assertIsNone(result['metadata'], '身份对不上就不能返回')
        self.assertIsNotNone(result['degraded'])

    def test_arxiv_id_matches_through_openalex_doi_form(self):
        """arXiv 编号要能命中：OpenAlex 按 10.48550/arxiv.<id> 索引。"""
        entry = openalex_payload('Attention Is All You Need')['results'][0]
        entry['doi'] = 'https://doi.org/10.48550/arxiv.1706.03762'
        entry['locations'] = [{'landing_page_url': 'https://arxiv.org/abs/1706.03762'}]
        client = FakeClient(openalex={'results': [entry]})
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(arxiv_id='1706.03762v7')
        self.assertEqual(result['metadata']['arxiv'], '1706.03762')
        self.assertEqual(result['metadata']['matched_by'], 'arxiv')

    def test_doi_that_matches_nothing_is_not_replaced_by_a_close_title(self):
        """给了 DOI 就要按 DOI 认人：标题再像也不是同一篇。"""
        entry = openalex_payload('Attention Is All You Need')['results'][0]
        entry['doi'] = 'https://doi.org/10.1/other'
        client = FakeClient(openalex={'results': [entry]})
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Attention Is All You Need', doi='10.9999/wanted')
        self.assertIsNone(result['metadata'])

    def test_missing_arguments_are_rejected_early(self):
        result = scholar.lookup()
        self.assertIsNone(result['metadata'])
        self.assertIn('需要 title', result['degraded'])

    def test_describe_never_invents_fields(self):
        text = scholar.describe({'title': 'T', 'year': 2017, 'cited_by': 5, 'source': 'openalex'})
        self.assertIn('2017', text)
        self.assertIn('被引 5 次', text)
        self.assertNotIn('DOI', text)
        self.assertEqual(scholar.describe(None), '未查到元数据')


if __name__ == '__main__':
    unittest.main()

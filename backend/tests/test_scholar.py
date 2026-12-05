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

    def __init__(self, openalex=None, crossref=None, fail=()):
        self.openalex = openalex
        self.crossref = crossref
        self.fail = set(fail)
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, params=None):
        self.calls.append(('openalex' if 'openalex' in url else 'crossref', params))
        name = 'openalex' if 'openalex' in url else 'crossref'
        if name in self.fail:
            raise scholar.httpx.ConnectError('offline')
        payload = self.openalex if name == 'openalex' else self.crossref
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
        self.assertEqual([name for name, _ in client.calls], ['openalex', 'crossref'])

    def test_both_sources_down_says_so_without_numbers(self):
        client = FakeClient(fail={'openalex', 'crossref'})
        with patch.object(scholar.httpx, 'Client', return_value=client):
            result = scholar.lookup(title='Anything')
        self.assertIsNone(result['metadata'])
        self.assertIn('openalex', result['degraded'])
        self.assertIn('crossref', result['degraded'])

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

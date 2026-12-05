# -*- coding: utf-8 -*-
"""代码复现性判定的测试。

这一块最容易"看起来做了、其实什么都没做"：搜到 github.com 就标"代码可用"。
所以用例集中在**不许夸大的那几种情形**：

1. 参考文献里的仓库不是这篇的实现；
2. 论文提到的依赖仓库（apex、coref）不是这篇的实现；
3. "will be released" 是承诺，不是事实；
4. 断网时必须是"未核验"，不能默认通过；
5. 仓库存在但自述不吻合时只能给"疑似"，不能给"官方"。
"""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ['RF_DATA_DIR'] = str(ROOT / '.cache' / 'tests' / uuid4().hex)

from app import reproducibility as rp  # noqa: E402
from app.db import connect, init_db  # noqa: E402

DOC = 'rp-a'


def reset():
    init_db()
    with connect() as con:
        con.execute('DELETE FROM pages')
        con.execute('DELETE FROM documents')


def add_page(text, page=1, doc_id=DOC, title='Longformer: The Long-Document Transformer',
             arxiv_id='2004.05150'):
    with connect() as con:
        if page == 1:
            con.execute('INSERT OR REPLACE INTO documents(id,filename,sha256,title,arxiv_id,version) '
                        'VALUES (?,?,?,?,?,1)',
                        (doc_id, f'{doc_id}.pdf', (doc_id[-1] * 64)[:64], title, arxiv_id))
        # pages 的宽高是 NOT NULL（版面重建要用），测试里给 0 即可：复现性只看文字。
        con.execute('INSERT OR REPLACE INTO pages(document_id,page,text,width,height) '
                    'VALUES (?,?,?,0,0)', (doc_id, page, text))


GOOD = {'ok': True, 'full_name': 'allenai/longformer', 'stars': 2205, 'forks': 300,
        'pushed_at': '2024-01-02T00:00:00Z', 'created_at': '2020-03-01T00:00:00Z',
        'description': 'Longformer: The Long-Document Transformer', 'archived': False,
        'language': 'Python', 'license': 'Apache-2.0'}
OTHER = {'ok': True, 'full_name': 'NVIDIA/apex', 'stars': 9017, 'forks': 2100,
         'pushed_at': '2023-01-02T00:00:00Z', 'created_at': '2018-05-01T00:00:00Z',
         'description': 'A PyTorch Extension', 'archived': False, 'language': 'Python',
         'license': 'BSD-3-Clause'}


class LinkTest(unittest.TestCase):
    def setUp(reset_self=None):
        reset()

    def test_badges_and_site_paths_are_not_repos(self):
        text = 'see https://github.com/orgs/allenai/repositories and https://github.com/features/actions'
        self.assertEqual(rp.links(text), [])

    def test_git_suffix_is_trimmed(self):
        found = rp.links('code at https://github.com/allenai/longformer.git')
        self.assertEqual(found[0]['url'], 'https://github.com/allenai/longformer')
        self.assertEqual((found[0]['owner'], found[0]['repo']), ('allenai', 'longformer'))

    def test_reference_section_is_skipped(self):
        # 参考文献区里的仓库是别人的，不能算这篇论文的代码。
        reset()
        body = 'We introduce a new model.\n' + '\n'.join(
            f'[{i}] Author. 2019. A paper. https://github.com/someone/repo{i}' for i in range(1, 12))
        add_page(body)
        self.assertEqual(rp.scan(DOC)['repos'], [])

    def test_legit_link_on_body_page_is_kept(self):
        reset()
        add_page('Equal contribution. 1https://github.com/allenai/longformer To address this, we present.')
        found = rp.scan(DOC)['repos']
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['page'], 1)


class StatementTest(unittest.TestCase):
    def setUp(self):
        reset()

    def test_release_promise_is_not_availability(self):
        add_page('We will release the code upon publication.')
        result = rp.scan(DOC)
        self.assertEqual(result['stated'], [])
        self.assertTrue(result['promised'])

    def test_available_statement_is_recorded(self):
        add_page('Our code is publicly available for research use.')
        self.assertTrue(rp.scan(DOC)['stated'])


class VerdictTest(unittest.TestCase):
    def setUp(self):
        reset()

    def test_official_needs_repository_to_describe_the_paper(self):
        add_page('1https://github.com/allenai/longformer We present Longformer.')
        with mock.patch.object(rp, 'probe', return_value=GOOD):
            verdict = rp.assess(DOC)
        self.assertEqual(verdict['verdict'], 'official')
        self.assertEqual(verdict['repos'][0]['state'], 'official')

    def test_dependency_repository_is_not_the_implementation(self):
        add_page('Our current implementation is fast. 12https://github.com/NVIDIA/apex')
        with mock.patch.object(rp, 'probe', return_value=OTHER):
            verdict = rp.assess(DOC)
        self.assertEqual(verdict['verdict'], 'silent')
        self.assertEqual(verdict['repos'][0]['state'], 'third_party')
        self.assertIn('都不是作者自己的实现', verdict['why'])

    def test_existing_but_unrelated_repository_is_only_likely(self):
        # 作者语气给了链接、仓库也在，但自述跟论文对不上 —— 只能说"疑似"。
        add_page('Our code is available at https://github.com/someone/attention-impl')
        with mock.patch.object(rp, 'probe', return_value=OTHER):
            verdict = rp.assess(DOC)
        self.assertNotEqual(verdict['verdict'], 'official')
        self.assertEqual(verdict['repos'][0]['state'], 'likely')

    def test_offline_is_unverified_not_official(self):
        add_page('1https://github.com/allenai/longformer')
        verdict = rp.assess(DOC, probe_network=False)
        self.assertEqual(verdict['verdict'], 'unverified')
        self.assertEqual(verdict['repos'][0]['state'], 'unverified')
        self.assertFalse(verdict['network'])
        self.assertIn('断网不代表没有代码', verdict['why'])

    def test_failed_request_is_unverified(self):
        add_page('1https://github.com/allenai/longformer')
        with mock.patch.object(rp, 'probe', return_value={'ok': False, 'status': None,
                                                          'error': 'DNS 失败'}):
            verdict = rp.assess(DOC)
        self.assertEqual(verdict['verdict'], 'unverified')

    def test_promised_code_is_reported_as_promise(self):
        add_page('We will release our code in the future.')
        verdict = rp.assess(DOC, probe_network=False)
        self.assertEqual(verdict['verdict'], 'promised')

    def test_silent_is_not_a_negative_claim(self):
        add_page('We describe the model without any code statement.')
        verdict = rp.assess(DOC, probe_network=False)
        self.assertEqual(verdict['verdict'], 'silent')
        self.assertIn('既不能证明不能复现', verdict['why'])


class VersionTest(unittest.TestCase):
    def setUp(self):
        reset()

    def test_new_version_moving_from_promise_to_repository_counts_as_improvement(self):
        reset()
        add_page('We will release our code in the future.', page=1, doc_id='rp-v1')
        with connect() as con:
            con.execute("UPDATE documents SET version=1 WHERE id='rp-v1'")
        add_page('1https://github.com/allenai/longformer', page=1, doc_id='rp-v7')
        with connect() as con:
            con.execute("UPDATE documents SET version=7 WHERE id='rp-v7'")
        with mock.patch.object(rp, 'probe', return_value=GOOD):
            report = rp.compare_versions('rp-v1', 'rp-v7')
        self.assertTrue(report['changed'])
        self.assertEqual((report['old']['verdict'], report['new']['verdict']),
                         ('promised', 'official'))
        self.assertGreater(report['moved'], 0)


if __name__ == '__main__':
    unittest.main()

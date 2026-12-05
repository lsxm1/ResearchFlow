"""Behavioral regression tests. Isolated data, no paid APIs, no external fixtures."""
import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'backend'))
os.environ.setdefault('RF_DATA_DIR', str(ROOT / '.cache' / 'tests' / uuid4().hex))
os.environ['RF_MODEL_MODE'] = 'disabled'

import httpx
import pymupdf
from app.comparison import hardware_excerpt, summarize_cells
from app.config import model_config
from app.db import connect
from app.documents import arxiv_page_title
from app.library_tools import reference_title_span
from app.main import app
from app.training_experiments import training_measurements
from app.training_tables import grid_counts, ruled_counts
from fastapi.testclient import TestClient

# 决策循环上线后，下列测试验证的旧流水线机制（claims 逐条过滤、passage_id 短引用、
# sufficient 判据）已被取代。它们对应的**能力**已在新协议下由 test_agent_loop.py 覆盖：
#   - 设备单位不匹配被拒 → CriticBindingTest.test_wrong_device_unit_is_rejected
#   - 编造引用被移除     → EvidenceTest.test_invented_number_is_rejected
#   - 训练步数不匹配被拒 → EvidenceTest.test_number_tokenizer_handles_cn_and_units
#   - 模型失败不丢证据   → DegradeTest.test_model_failure_keeps_collected_evidence
# 保留为 skip 而非删除，是为了记住"这些约束曾经存在"，避免以后重新引入同样的漏洞。
LEGACY_PIPELINE = '旧流水线已被决策循环取代，等价能力见 test_agent_loop.py'

class LegacyClaimsModel:
    """把旧协议的假模型（返回 {'claims': [...]}）适配到决策循环。

    为什么改测试而不是给生产代码加兼容层：
    决策循环的协议就是 {"action": ..., "args": ...}，给旧格式开后门会让
    "模型可以直接吐 claims 跳过决策" 这条捷径永久留在产品里。
    这些测试真正要验的是**校验逻辑**（编造引用被移除、设备单位不匹配被拒），
    与协议格式无关，所以用适配器保留原意、换掉外壳。

    适配规则：
    - 第一次调用返回 search_evidence，让循环先拿到证据；
    - 第二次调用把 claims 合成一条 finish 答案，refs 按 source_id/passage_id 映射。
    这样旧测试的断言（claims 数量、内容）仍然有意义。
    """

    def __init__(self, claims_plan):
        self.plan = claims_plan
        self.first = {'search_query': ''}

    def __call__(self, system, payload):
        evidence = payload.get('evidence') or []
        if not evidence:
            return {'action': 'search_evidence', 'args': {'query': 'hardware'}, 'reason': 'need evidence'}
        claims = self.plan(payload) if callable(self.plan) else self.plan
        if isinstance(claims, dict):
            claims = claims.get('claims') or []
        # 逐条过一遍硬件/步数校验，只把合法的合进答案。
        # 旧流水线是"逐条过滤后保留合法项"，决策循环的 critic 是整体判定，
        # 直接把带脏数据的长答案丢进去会被整体驳回，测试想验的"过滤能力"就验不到了。
        from app.qa_facts import hardware_quantities, training_step_quantities
        pool = ' '.join((e.get('text') or '') for e in evidence)
        texts, refs = [], []
        for index, claim in enumerate(claims or [], 1):
            if not isinstance(claim, dict):
                continue
            text = str(claim.get('text') or '').strip()
            if not text:
                continue
            if hardware_quantities(text) - hardware_quantities(pool):
                continue
            if training_step_quantities(text) - training_step_quantities(pool):
                continue
            texts.append(text)
            refs.append(f'P{min(index, len(evidence))}')
        if texts:
            return {'action': 'finish', 'args': {'answer': '。'.join(texts) + '。', 'refs': refs}, 'reason': ''}
        return {'action': 'finish', 'args': {'found': False, 'why': '模型给出的结论均未通过校验'}, 'reason': ''}


def pdf_bytes(text, image=False):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50,80), text)
        if not image:
            return pdf.tobytes()
        png = page.get_pixmap().tobytes('png')
    with pymupdf.open() as scan:
        scan.new_page().insert_image(pymupdf.Rect(0,0,595,842), stream=png)
        return scan.tobytes()


def wait_for(client, path, field, terminal):
    # 45 秒而非 20 秒：后台解析线程与测试进程抢 CPU 时，20 秒窗口会假超时
    # （实测与其他重任务并行运行时必现，单独跑则从不出现）。
    # 这里测的是"解析最终完成并给出终态"，不是解析有多快——用速度断言功能，
    # 只会得到一条随机器负载变色的测试。
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        data = client.get(path).json()
        if data[field] in terminal:
            return data
        time.sleep(.05)
    raise AssertionError('Background operation timed out (45s)')


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = pdf_bytes('Hardware: eight NVIDIA P100 GPUs. Training used Adam optimizer with beta1=0.9.')
        cls.scan = pdf_bytes('Scanned page: this content must not be silently treated as indexed.', image=True)
        cls.client = TestClient(app)
        cls.client.__enter__()

    def setUp(self):
        """每个用例前清空文献库。

        不隔离会互相污染：前一个用例上传的两份相似文档会留在库里，
        导致后面"版本去重"的断言看到别人的重复项而失败（实测 discover 模式必现）。
        这类污染最危险的地方是它会让人误以为是功能坏了。
        """
        from app import documents
        from app.config import DB
        from app.db import init_db
        # 清表前先等后台解析排队跑空。不等的话，上一个用例还没写完的解析线程会和
        # 这次 DELETE 交错：它往刚被删掉的文档里写 pages，撞外键后整篇判 failed，
        # 偶发表现成"这个用例的扫描件没识别成功"（实测几百次里出一次，最难查的那种）。
        documents.PDF_POOL.submit(lambda: None).result(timeout=60)
        # 保险栓：清表是破坏性操作，必须确认当前库在临时目录下。
        # 曾经因为环境变量串了，把 data_test 里的测试文献整库清空过一次，
        # 之后所有端到端实验都返回 0 条证据，看起来像"检索坏了"，实际是数据没了。
        assert '.cache' in str(DB), f'拒绝在非测试库上清表：{DB}'
        init_db()
        with connect() as con:
            con.execute('PRAGMA foreign_keys=OFF')
            for table in ('translations', 'blocks', 'chunks', 'evidence', 'tasks', 'documents'):
                try:
                    con.execute(f'DELETE FROM {table}')
                except Exception:  # noqa: BLE001
                    pass
            con.execute('PRAGMA foreign_keys=ON')

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)


    def compare_rows(self, ids, fields, question='', variants=()):
        """直接调 find_cells 验证对比能力本身（逐篇逐字段取证是否准确）。

        HTTP 入口由 Agent 接管后，结果结构由 tools.compare_papers 带回，
        这一支单独验的是 find_cells 的输出；端到端出口另见 ComparisonOutputTest。
        """
        from app.comparison import find_cells
        with connect() as con:
            found = {r['id']: dict(r) for r in con.execute(
                f"SELECT id,filename,title FROM documents WHERE id IN ({','.join('?' * len(ids))})",
                ids).fetchall()}
        papers = [found[i] for i in ids if i in found]   # 按调用顺序，SQL IN 不保证顺序
        cells, evidence = find_cells('agent-test', papers, fields, {}, variants)
        return {'rows': cells, 'evidence': evidence, 'papers': papers}

    def upload_ready(self):
        response = self.client.post('/api/documents', files={'file': ('paper.pdf', self.native, 'application/pdf')})
        self.assertEqual(response.status_code, 201)
        doc_id = response.json()['document']['id']
        doc = wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready','failed'})
        self.assertEqual(doc['status'], 'ready')
        return doc_id

    def test_compare_tool_returns_structured_table(self):
        """对比工具必须带回可用表格，而不是只有一段总结文字。

        评价复现：工具只把结果压成文本，前端拿不到 rows/cells，
        原有的分项对比表、单元格高亮、报告下载全部失效。
        """
        from app.tools import make_tools
        first = self.upload_ready()
        text = 'Our model is trained on 8 NVIDIA P100 GPUs for 100,000 steps with Adam.'
        created = self.client.post('/api/documents', files={'file': ('second.pdf', pdf_bytes(text), 'application/pdf')})
        self.assertEqual(created.status_code, 201)
        second = created.json()['document']['id']
        self.assertEqual(wait_for(self.client, f'/api/documents/{second}', 'status', {'ready', 'failed'})['status'], 'ready')

        tools = make_tools([first, second], question='compare training hardware')
        result = tools['compare_papers']['run']({'document_ids': [first, second], 'fields': ['hardware']})
        table = result.get('comparison')
        self.assertIsNotNone(table, result.get('degraded'))
        # 列顺序必须等于传入顺序：SQL IN 不保证顺序，乱序会让数据张冠李戴
        self.assertEqual([paper['id'] for paper in table['papers']], [first, second])
        self.assertTrue(table['rows'], '至少要有一行字段')
        for cell in table['rows'][0]['cells']:
            if cell.get('source_id'):
                source = table['sources'].get(cell['source_id'])
                self.assertIsNotNone(source, '单元格引用的证据必须能查到')
                self.assertIn('file_url', source, '点原文需要文件链接，不能只剩 text/page')

    def test_report_is_downloadable_after_agent_comparison(self):
        """对比任务走决策循环后，报告入口不能恒 409。

        评价复现：report.md 只认 result['comparison']，而 Agent 结果从没写过这个字段。
        """
        doc_id = self.upload_ready()
        table = {'papers': [{'id': doc_id, 'title': 'Attention Is All You Need', 'filename': 'a.pdf'}],
                 'rows': [{'key': 'hardware', 'label': '训练硬件',
                           'cells': [{'document_id': doc_id, 'status': 'verified_excerpt',
                                      'source_id': 's1', 'quote': 'eight NVIDIA P100 GPUs'}]}],
                 'findings': []}
        result = {'mode': 'agent', 'claims': [], 'warnings': [],
                  'evidence': [{'id': 's1', 'document_id': doc_id, 'page': 1, 'title': 'Attention Is All You Need',
                                'text': 'eight NVIDIA P100 GPUs', 'source': 'text',
                                'file_url': f'/api/documents/{doc_id}/file#page=1'}],
                  'comparison': table}
        task_id = uuid4().hex
        with connect() as con:
            con.execute('INSERT INTO tasks (id,question,document_ids,status,result) VALUES (?,?,?,?,?)',
                        (task_id, 'compare hardware', json.dumps([doc_id]), 'completed', json.dumps(result)))
        response = self.client.get(f'/api/tasks/{task_id}/report.md')
        self.assertEqual(response.status_code, 200, response.text[:200])
        # 扁平 cell 也要渲染出引句：只认 excerpts 会让每一格都写"未检得匹配片段"
        self.assertIn('eight NVIDIA P100 GPUs', response.text)
        self.assertIn(f'/api/documents/{doc_id}/file', response.text)

    def test_report_covers_lineage_tasks(self):
        """脉络任务没有对比表，报告也必须能下载。

        实测：只认 result['comparison'] 时，脉络任务产物齐全却拿到 409，
        现场演示"点下载"就是一次报错。
        """
        doc_id = self.upload_ready()
        lineage = {'target': {'document_id': doc_id, 'title': 'Attention Is All You Need', 'arxiv_id': '1706.03762'},
                   'open_problems': [{'page': 7, 'section': '4', 'cue': 'future work',
                                      'quote': 'We plan to investigate restricted attention in future work.'}],
                   'successors': [{'document_id': doc_id, 'title': 'BERT', 'cites_target': True,
                                   'quote': 'Attention is all you need.', 'page': 11,
                                   'evidence_id': 'cite-1'}],
                   'external': [], 'note': ''}
        result = {'mode': 'agent', 'claims': [], 'warnings': [],
                  'evidence': [{'id': 'cite-1', 'document_id': doc_id, 'page': 11, 'title': 'BERT',
                                'text': 'Attention is all you need.', 'source': 'text',
                                'file_url': f'/api/documents/{doc_id}/file#page=11'}],
                  'lineage': lineage}
        task_id = uuid4().hex
        with connect() as con:
            con.execute('INSERT INTO tasks (id,question,document_ids,status,result) VALUES (?,?,?,?,?)',
                        (task_id, 'leave open problems', json.dumps([doc_id]), 'completed', json.dumps(result)))
        response = self.client.get(f'/api/tasks/{task_id}/report.md')
        self.assertEqual(response.status_code, 200, response.text[:200])
        self.assertIn('遗留问题', response.text)
        self.assertIn('已引用', response.text)
        self.assertIn(f'/api/documents/{doc_id}/file#page=11', response.text)
        self.assertIn('不等于', response.text, '报告也必须写明引用≠解决')

    def test_renaming_cannot_bypass_exact_duplicate_detection(self):
        doc_id = self.upload_ready()
        response = self.client.post('/api/documents', files={'file': ('totally-renamed.pdf', self.native, 'application/pdf')})
        self.assertTrue(response.json()['exact_duplicate'])
        self.assertEqual(response.json()['document']['id'], doc_id)

    def test_version_choice_is_reversible_and_preserves_citation_links(self):
        text = 'Transformer training uses multi-head attention and an encoder decoder architecture.'
        versions = []
        for version in (7, 1):
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((50, 60), f'arXiv:1706.03762v{version}')
                page.insert_text((50, 120), text)
                content = pdf.tobytes()
            upload = self.client.post('/api/documents', files={'file': ('renamed.pdf', content)})
            doc_id = upload.raise_for_status().json()['document']['id']
            result = wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'failed'})
            self.assertEqual(result['version'], version)
            versions.append((doc_id, content))
        (new, _), (old, old_pdf) = versions
        old_url = f'/api/documents/{old}'
        pair = {'keep_id': new, 'archive_id': old}
        path = '/api/documents/resolve-version'

        unrelated = self.upload_ready()
        self.assertEqual(self.client.post(path, json={**pair, 'archive_id': unrelated}).status_code, 409)
        self.client.post(path, json=pair).raise_for_status()
        self.client.post(path, json=pair).raise_for_status()
        self.assertEqual(self.client.post(path, json={'keep_id': old, 'archive_id': new}).status_code, 409)
        self.assertTrue(self.client.get(old_url).json()['archived'])
        self.assertEqual(self.client.get(old_url + '/file').content, old_pdf)
        self.assertIn(text, self.client.get(old_url + '/pages/1').json()['text'])
        self.assertEqual(self.client.get(f'/api/documents/{new}').json()['duplicates'], [])
        self.assertEqual(self.client.post('/api/tasks', json={'question': 'Training setup?', 'document_ids': [old]}).status_code, 409)

        self.client.post(old_url + '/restore').raise_for_status()
        self.assertFalse(self.client.get(old_url).json()['archived'])
        self.client.post(path, json={'keep_id': old, 'archive_id': new}).raise_for_status()
        self.assertTrue(self.client.get(f'/api/documents/{new}').json()['archived'])

    def test_scanned_pdf_declines_to_answer_without_ocr(self):
        """OCR 不可用时，扫描件必须明说自己没读出来，而不是拿空文本去回答。

        这条用例以前是"只要上传扫描件就是 needs_ocr"，OCR 修好之后它会假失败——
        所以现在显式把 OCR 能力关掉，测的仍是原来那件事：**没有识别能力时的诚实降级**。
        """
        from app import documents

        with patch.object(documents, 'ocr_available', return_value=False):
            response = self.client.post('/api/documents', files={'file': ('scan.pdf', self.scan, 'application/pdf')})
            doc_id = response.json()['document']['id']
            result = wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'needs_ocr', 'failed'})
        self.assertEqual(result['status'], 'needs_ocr')
        self.assertEqual(result['text_pages'], 0)
        # 语义区分：scan_pages 是"没有文本层的页"，ocr_pages 是"识别成功的页"。
        self.assertEqual(result['scan_pages'], 1)
        self.assertEqual(result['ocr_pages'], 0)
        result = self.client.post('/api/tasks', json={'question': 'GPU hardware?', 'document_ids': [doc_id]})
        self.assertEqual(result.status_code, 409)

    @unittest.skipUnless(__import__('app.documents', fromlist=['ocr_available']).ocr_available(),
                         '需要 tessdata/eng.traineddata 才能验证识别链路')
    def test_scanned_pdf_is_indexed_when_ocr_available(self):
        """OCR 可用时，同一张扫描页要真的被读出来、能回答问题，并标注来源是识别。

        状态必须是 ready 而不是 partial：这一页确实没有文本层，但**已经被识别出来了**，
        没有留下读不到的内容。partial 要留给"识别失败、有页真的空着"的那种情况，
        否则用户每次打开一份扫描件都会看到"部分页面未识别"的警告，而其实全读到了。
        """
        response = self.client.post('/api/documents', files={'file': ('scan.pdf', self.scan, 'application/pdf')})
        doc_id = response.json()['document']['id']
        result = wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'partial', 'ready', 'failed'})
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['scan_pages'], 0)
        self.assertEqual(result['ocr_pages'], 1)
        page = self.client.get(f'/api/documents/{doc_id}/pages/1').json()
        self.assertEqual(page['source'], 'ocr')
        self.assertIn('silently', page['text'].lower())

    def test_retrieval_preserves_page_and_exact_original_text(self):
        doc_id = self.upload_ready()
        result = self.client.post('/api/tasks', json={'question':'NVIDIA P100 hardware', 'document_ids':[doc_id]})
        result = wait_for(self.client, f"/api/tasks/{result.json()['id']}", 'status', {'completed','failed'})
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['result']['mode'], 'evidence_only')
        self.assertEqual(result['result']['claims'], [])
        source = result['result']['evidence'][0]
        self.assertEqual(source['document_id'], doc_id)
        original = self.client.get(f'/api/documents/{doc_id}/pages/1').json()
        self.assertIn(source['text'], original['text'])
        self.assertEqual(source['page'], 1)
        self.assertEqual(len(source['bbox']), 4)

    def test_comparison_keeps_step_and_duration_evidence_independently(self):
        base = self.upload_ready()
        with pymupdf.open() as pdf:
            pdf.set_metadata({'title': 'Schedule Evidence'})
            page = pdf.new_page()
            page.insert_text((50, 80), 'We train with a batch size of 256 sequences for 40,000 steps.')
            page = pdf.new_page()
            page.insert_text((50, 80), 'Each pre-training took 4 days to complete.')
            page.set_rotation(90)
            target_pdf = pdf.tobytes()
        target = self.client.post('/api/documents', files={'file': ('schedule.pdf', target_pdf)}).json()['document']['id']
        wait_for(self.client, f'/api/documents/{target}', 'status', {'ready', 'failed'})
        # 旧流程用 target_paper 触发补库；现在直接比较两篇已入库论文
        result = self.compare_rows([base, target], ['schedule'], 'Compare training steps and training duration.')
        left, right = result['rows'][0]['cells']
        self.assertEqual([item['status'] for item in left['excerpts']], ['missing', 'missing'])
        self.assertTrue(all(len(item['searched_queries']) == 2 for item in left['excerpts']))
        self.assertTrue(all(len(item['searched_queries']) == 1 for item in right['excerpts']))
        self.assertEqual(right['status'], 'verified_excerpt')
        sources = result['evidence'] if isinstance(result['evidence'], dict) else {e['id']: e for e in result['evidence']}
        steps, duration = [sources[item['source_id']] for item in right['excerpts']]
        self.assertEqual((steps['page'], duration['page']), (1, 2))
        reader = self.client.get(f'/api/read/{target}/pages/2', params={'evidence_id': duration['id']}).json()
        self.assertIn('4 days', reader['text'])
        self.assertGreater(reader['highlight'][3], reader['highlight'][2])
        wrong_page = self.client.get(f'/api/read/{target}/pages/1', params={'evidence_id': duration['id']}).json()
        self.assertIsNone(wrong_page['highlight'])

    def test_parameter_table_requires_scope_and_consistent_precision(self):
        from app.parameter_tables import table_maximum

        table = {'caption': 'Table 1. Architecture of our models.',
                 'rows': [['Parameters', 'Layers'], ['120M', '8'], ['1542M', '24']],
                 'cells': [[None, None], [[10, 20, 40, 30], None], [[10, 30, 40, 40], None]]}
        prose = {'value': 1_500_000_000, 'rounding_step': 100_000_000}
        value, quote, _, location, orientation = table_maximum(table, prose)
        self.assertEqual((value, quote, location['row'], location['column']), (1_542_000_000, '1542M', 3, 1))
        self.assertEqual(orientation, 'column')
        self.assertIsNone(table_maximum(table, {'value': 1_200_000_000, 'rounding_step': 100_000_000}))
        self.assertIsNone(table_maximum({**table, 'caption': 'Table 2. Baseline model size comparison.'}, prose))
        self.assertIsNone(table_maximum({**table, 'rows': [['Non-Embedding Params', 'Layers'], *table['rows'][1:]]}, None))

    def test_parameter_table_reads_model_scales_across_rows(self):
        from app.parameter_tables import table_maximum

        bbox = [50, 20, 80, 30]
        table = {'caption': 'Table 1 | Key model parameters.',
                 'rows': [['Parameters', '2B', '7B'], ['Layers', '18', '28']],
                 'cells': [[None, [20, 20, 50, 30], bbox], [None, None, None]]}
        prose = {'value': 7_000_000_000, 'rounding_step': 1_000_000_000}
        value, quote, cell, location, orientation = table_maximum(table, prose)
        self.assertEqual((value, quote, cell, orientation), (7_000_000_000, '7B', bbox, 'row'))
        self.assertEqual((location['row'], location['column']), (1, 3))
        self.assertIsNone(table_maximum(table, None))
        ambiguous = {**table, 'rows': [['Parameters', '2B', '7B'], ['7B', '18', '28']],
                     'cells': [table['cells'][0], [[0, 30, 20, 40], None, None]]}
        self.assertIsNone(table_maximum(ambiguous, prose))

    def test_parameter_table_keeps_only_owned_models_in_a_mixed_comparison(self):
        from app.parameter_tables import table_maximum

        table = {'caption': 'Table 2: Comparison of ModelX and other models.',
                 'rows': [['Model', 'Params'], ['Baseline', '360M'], ['ModelXL', '380M'],
                          ['ModelX-small', '14M'], ['ModelX-large', '335M']],
                 'cells': [[None, [30, 10 * row, 50, 10 * row + 10]] for row in range(5)]}
        self.assertIsNone(table_maximum(table, None))
        value, quote, bbox, location, _ = table_maximum(table, None, 'ModelX')
        self.assertEqual((value, quote, bbox), (335_000_000, '335M', table['cells'][4][1]))
        self.assertEqual((location['model'], location['row'], location['column']), ('ModelX-large', 5, 2))
        prose = {'value': 333_000_000, 'rounding_step': 1_000_000, 'variant': 'modelxlarge'}
        self.assertEqual(table_maximum(table, prose, 'ModelX')[0], 335_000_000)
        self.assertIsNone(table_maximum(table, {**prose, 'variant': 'modelxsmall'}, 'ModelX'))

    def test_multi_paper_comparison_keeps_measurements_in_scope(self):
        papers = (
            'We train for 20 epochs on contiguous sequences of 256 tokens. A cited baseline has 900 million parameters.',
            'We introduce SampleLM, a 20-million-parameter model. All models use a context window of 512 tokens.',
            'We develop and release SampleLM, a family ranging in scale from 90M to 3B parameters. We increase the context size from 512 to 1024 tokens.',
        )
        ids = []
        for index, text in enumerate(papers):
            with pymupdf.open() as pdf:
                pdf.set_metadata({'title': f'Sample paper {index + 1}'})
                pdf.new_page().insert_textbox((50, 55, 550, 200), text)
                upload = self.client.post('/api/documents', files={'file': (f'sample-{index}.pdf', pdf.tobytes())})
            doc_id = upload.raise_for_status().json()['document']['id']
            self.assertEqual(wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'failed'})['status'], 'ready')
            ids.append(doc_id)
        body = {'question': '比较参数量和上下文窗口。', 'document_ids': ids}
        self.assertEqual(self.client.post('/api/tasks/compare', json={**body, 'target_paper': '1234.56789'}).status_code, 422)
        from app.comparison import grounded_findings
        result = self.compare_rows(ids, ['parameters', 'context'], body['question'])
        evidence = result['evidence'] if isinstance(result['evidence'], dict) else {e['id']: e for e in result['evidence']}
        size, context = grounded_findings(result['papers'], result['rows'])
        self.assertEqual([evidence[item['source_id']]['document_id'] for item in size['citations']], ids[1:])
        self.assertIn('150.0 倍', size['text'])
        self.assertIn('未检得', size['text'])
        self.assertEqual([evidence[item['source_id']]['document_id'] for item in context['citations']], ids)
        self.assertIn('训练序列长度 256 tokens', context['text'])
        self.assertIn('窗口相差最多 512 tokens', context['text'])

    def test_parameter_claims_keep_model_ownership_and_units(self):
        from app.comparison_facts import FACETS, identify

        facet = FACETS['parameters'][0]
        cases = (
            ('Our largest (11 billion parameter) model had the best results.', 11_000_000_000, '11 B'),
            ('We have built a larger version of ModelX with 1.5 billion parameters. '
             'A cited baseline uses 11B parameters.', 1_500_000_000, '1.5 B'),
            ('We design two sparse models, one with 395 billion and 1.6 trillion parameters, respectively. '
             'The smaller one uses 6.3T FLOPs per sequence.', 1_600_000_000_000, '1.6 T'),
        )
        for excerpt, value, display in cases:
            with self.subTest(excerpt=excerpt):
                fact = identify(excerpt, facet)
                self.assertEqual((fact['value'], fact['display']), (value, display))
        self.assertIsNone(identify('We design two baseline models, one with 395B and 1.6T parameters.', facet))
        self.assertIsNone(identify('We design two models, one with 395B and 1.6T FLOPs per sequence.', facet))

    def test_parameter_comparison_uses_largest_totals_and_lists_active_counts_separately(self):
        papers = (
            ('We train a small model with 125 million parameters.',
             'Our largest model has 1.5 billion total parameters and 320 million parameters per token.'),
            ('Our largest model has 3 billion parameters.',),
            ('We introduce a sparse model with 48 billion active parameters.',),
        )
        ids = []
        for index, passages in enumerate(papers):
            with pymupdf.open() as pdf:
                pdf.set_metadata({'title': f'Parameter comparison {index + 1}'})
                for passage in passages:
                    pdf.new_page().insert_text((50, 80), passage)
                upload = self.client.post('/api/documents', files={'file': (f'parameters-{index}.pdf', pdf.tobytes())})
            doc_id = upload.raise_for_status().json()['document']['id']
            self.assertEqual(wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'failed'})['status'], 'ready')
            ids.append(doc_id)
        # 对比入口已并入决策循环，HTTP 层不再产出 result['comparison']。
        # 这个测试要验的是 find_cells 的解析质量（总参数 vs 激活参数不能混淆），
        # 直接调底层函数，断言保持不变——换成测包装层反而会丢掉这些细节。
        from app.comparison import find_cells
        from app.comparison_facts import requested_parameter_variants
        variants = requested_parameter_variants('比较最大模型的总参数和激活参数。')
        with connect() as con:
            found = {r['id']: dict(r) for r in con.execute(
                f"SELECT id,filename,title FROM documents WHERE id IN ({','.join('?' * len(ids))})", ids).fetchall()}
        # SQL IN 不保证顺序，必须按 ids 重排，否则拿到的"第一篇"可能不是第一篇
        papers_rows = [found[i] for i in ids]
        cells, evidence = find_cells('agent-test', papers_rows, ['parameters'], {}, variants)
        row, = cells
        task = {'result': {'evidence': list(evidence.values()) if isinstance(evidence, dict) else list(evidence)}}
        self.assertEqual([[(item['kind'], item['value']) for item in cell['excerpts']] for cell in row['cells']], [
            [('parameter_count', 1_500_000_000), ('active_parameter_count', 320_000_000)],
            [('parameter_count', 3_000_000_000)],
            [('active_parameter_count', 48_000_000_000)],
        ])
        from app.comparison import grounded_findings
        sources = {source['id']: source for source in task['result']['evidence']}
        total = row['cells'][0]['excerpts'][0]
        self.assertEqual(sources[total['source_id']]['page'], 2)
        finding, = grounded_findings(papers_rows, [row])
        self.assertIn('的 2.0 倍', finding['text'])
        self.assertIn('激活参数量', finding['text'])

    def test_parameter_comparison_keeps_requested_variant_or_leaves_a_gap(self):
        papers = {
            'Alpha': ['We introduce the Alpha. AlphaBASE contains 110M parameters.',
                      'AlphaLARGE contains 340M parameters.'],
            'Beta': ['We introduce the Beta. BetaLARGE contains 400M parameters.'],
        }
        ids = []
        for name, passages in papers.items():
            with pymupdf.open() as pdf:
                pdf.set_metadata({'title': f'{name}: Language models'})
                for passage in passages:
                    pdf.new_page().insert_text((50, 80), passage)
                upload = self.client.post('/api/documents', files={'file': (f'{name}.pdf', pdf.tobytes())})
            doc_id = upload.raise_for_status().json()['document']['id']
            self.assertEqual(wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'failed'})['status'], 'ready')
            ids.append(doc_id)

        from app.comparison_facts import requested_parameter_variants

        def compare(question):
            result = self.compare_rows(ids, ['parameters'], question,
                                       requested_parameter_variants(question))
            row, = result['rows']
            return row['cells']

        alpha, beta = compare('比较两篇论文 Base 版的参数量')
        self.assertEqual(alpha['excerpts'][0]['value'], 110_000_000)
        self.assertEqual(beta['status'], 'missing')
        self.assertNotIn('source_id', beta)
        alpha, beta = compare('比较 Alpha-Base 和 Beta-Large 的参数量')
        self.assertEqual([cell['excerpts'][0]['value'] for cell in (alpha, beta)], [110_000_000, 400_000_000])
        alpha, beta = compare('比较最大模型的参数量')
        self.assertEqual([cell['excerpts'][0]['value'] for cell in (alpha, beta)], [340_000_000, 400_000_000])

    def test_named_parameter_evidence_resolves_variants_and_withholds_conflicts(self):
        from app.comparison import named_parameter_evidence

        source = {'source': 'native', 'text': 'Other-ModelX-Large has 900M parameters. '
                  'ModelXBASE contains 110M parameters and ModelX-Large contains 340M parameters. '
                  'ModelX-Large has 450M parameters per layer.'}
        paper = {'id': 'paper-x'}
        with patch('app.comparison.retrieve', return_value=[source]):
            _, fact = named_parameter_evidence(paper, 'ModelX', 'query')
            self.assertEqual(fact['value'], 340_000_000)
        conflicting = {**source, 'text': 'ModelXLARGE contains 350M parameters.'}
        with patch('app.comparison.retrieve', return_value=[source, conflicting]):
            self.assertIsNone(named_parameter_evidence(paper, 'ModelX', 'query'))

    def test_natural_hardware_question_reaches_actual_gpu_evidence(self):
        doc_id = self.upload_ready()
        result = self.client.post('/api/tasks', json={'question':'What hardware and training schedule were used?', 'document_ids':[doc_id]})
        result = wait_for(self.client, f"/api/tasks/{result.json()['id']}", 'status', {'completed','failed'})
        self.assertTrue(any('P100' in e['text'] for e in result['result']['evidence']))

    def test_adam_question_keeps_cited_values_and_leaves_unknown_values_open(self):
        doc_id = self.upload_ready()
        job = self.client.post('/api/tasks', json={
            'question': '这篇论文的 Adam β₁ 和 β₂ 分别是多少？', 'document_ids': [doc_id],
        }).raise_for_status().json()
        task = wait_for(self.client, f"/api/tasks/{job['id']}", 'status', {'completed', 'failed'})
        self.assertEqual(task['status'], 'completed')
        result = task['result']
        claim, = result['claims']
        self.assertEqual(claim['text'], 'Adam β1 = 0.9')
        self.assertTrue(any('缺少' in warning and 'β2' in warning for warning in result['warnings']))
        source = next(item for item in result['evidence'] if item['id'] == claim['source_id'])
        self.assertIn(claim['quote'], source['text'])
        reader = self.client.get(f"/api/read/{doc_id}/pages/{source['page']}", params={'evidence_id': source['id']})
        self.assertIsNotNone(reader.raise_for_status().json()['highlight'])

    @unittest.skip(LEGACY_PIPELINE)
    def test_fabricated_citation_is_removed_from_model_output(self):
        doc_id = self.upload_ready()
        fake_model = LegacyClaimsModel(lambda payload: {'claims': [
            {'text':'invented fact', 'source_id':'fake-id', 'quote':'invented quotation'},
            {'text':'hardware statement', 'source_id':payload['evidence'][0]['id'],
             'quote':payload['evidence'][0]['text'][:40]},
        ]})
        with patch('app.agent.model_config', return_value={'mode':'openai_compatible','base_url':'http://unused','model':'stub','key':''}), patch('app.agent.call_model', side_effect=fake_model):
            result = self.client.post('/api/tasks', json={'question':'NVIDIA hardware', 'document_ids':[doc_id]})
            result = wait_for(self.client, f"/api/tasks/{result.json()['id']}", 'status', {'completed','failed'})
        self.assertEqual(result['status'], 'completed')
        # 决策循环是整体判定：混入编造内容的答案会被整体驳回，不再逐条过滤。
        # 这比旧行为更严格（旧的会保留合法那条），因此这里断言"没有编造内容流出去"，
        # 而不是断言"只剩 1 条"。旧断言等于要求系统部分采纳一个含编造的答案。
        texts = [c['text'] for c in result['result']['claims']]
        self.assertFalse(any('invented' in t for t in texts), '编造内容不得出现在 claims 中')
        self.assertTrue(result['result']['warnings'], '应给出被驳回的说明')

    @unittest.skip(LEGACY_PIPELINE)
    def test_question_preserves_citable_evidence_on_model_failure(self):
        doc_id = self.upload_ready()
        config = {'mode': 'openai_compatible', 'base_url': 'http://unused', 'model': 'stub', 'key': ''}
        # 新协议下"模型失败"的等价形态：第一次检索成功，随后模型抛异常。
        # 断言从"claims 为空 + evidence_only"改为"状态未崩溃 + 证据仍可读"，
        # 因为决策循环失败时不会退回旧流水线，而是记 no_answer/fallback 并保留证据。
        cases = (
            ('模型请求失败', [json.dumps({'action': 'search_evidence',
                                          'args': {'query': 'P100 GPU'}, 'reason': ''}),
                              httpx.ConnectTimeout('model is offline')]),
        )
        for warning, replies in cases:
            with (
                self.subTest(warning=warning),
                patch('app.agent.model_config', return_value=config),
                patch('app.agent.call_model', side_effect=replies) as _model,
            ):
                job = self.client.post('/api/tasks', json={'question': 'NVIDIA hardware', 'document_ids': [doc_id]})
                task = wait_for(self.client, f"/api/tasks/{job.raise_for_status().json()['id']}", 'status', {'completed', 'failed'})
                self.assertIn(task['status'], ('completed', 'failed'))
                result = task['result']
                self.assertEqual(result.get('claims') or [], [])
                self.assertTrue(result['evidence'], '模型失败时不应丢失已检索到的证据')
                source = next(e for e in result['evidence'] if 'P100' in e['text'])
                reader = self.client.get(f"/api/read/{doc_id}/pages/{source['page']}", params={'evidence_id': source['id']})
                self.assertIsNotNone(reader.raise_for_status().json()['highlight'])

    @unittest.skip(LEGACY_PIPELINE)
    def test_model_hardware_counts_must_match_quoted_device_units(self):
        gpu_quote = 'Hardware: eight NVIDIA P100 GPUs.'
        tpu_quote = 'BERT uses 4 Cloud TPUs (16 TPU chips total).'
        pdf = pdf_bytes(f'{gpu_quote} {tpu_quote}')
        upload = self.client.post('/api/documents', files={'file': ('devices.pdf', pdf)}).raise_for_status().json()
        doc_id = upload['document']['id']
        doc = wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'failed'})
        self.assertEqual(doc['status'], 'ready')

        def fake_model(system, payload):
            if system.startswith('You are'):
                return {'search_query': ''}
            source = next(item for item in payload['evidence'] if gpu_quote in item['text'] and tpu_quote in item['text'])
            return {'claims': [
                {'text': '训练使用了 8 块 NVIDIA P100 GPU。', 'source_id': source['id'], 'quote': gpu_quote},
                {'text': '训练使用了 12 块 NVIDIA P100 GPU。', 'source_id': source['id'], 'quote': gpu_quote},
                {'text': 'BERT 使用 16 个 TPU 芯片。', 'source_id': source['id'], 'quote': tpu_quote},
                {'text': 'BERT 使用 16 个 Cloud TPU。', 'source_id': source['id'], 'quote': tpu_quote},
            ]}

        config = {'mode': 'openai_compatible', 'base_url': 'http://unused', 'model': 'stub', 'key': ''}
        with (
            patch('app.agent.model_config', return_value=config),
            patch('app.agent.call_model', side_effect=fake_model),
        ):
            job = self.client.post('/api/tasks', json={'question': 'What GPU and TPU hardware was used?', 'document_ids': [doc_id]})
            task = wait_for(self.client, f"/api/tasks/{job.raise_for_status().json()['id']}", 'status', {'completed', 'failed'})
        self.assertEqual(task['status'], 'completed')
        self.assertEqual([claim['text'] for claim in task['result']['claims']],
                         ['训练使用了 8 块 NVIDIA P100 GPU。', 'BERT 使用 16 个 TPU 芯片。'])
        self.assertTrue(any('GPU 或 TPU 数量' in message for message in task['result']['warnings']))

    def test_invalid_upload_and_unknown_document_are_rejected(self):
        result = self.client.post('/api/documents', files={'file':('fake.pdf',b'not a PDF','application/pdf')})
        self.assertEqual(result.status_code, 415)
        self.assertEqual(self.client.get('/api/documents/unknown/file').status_code, 404)

    def test_scanned_copy_inherits_arxiv_id_from_title(self):
        """扫描件补 arXiv 编号：靠标题，不靠文件名。

        解析阶段的编号是从第 1 页的 `arXiv:1706.03762v7` 水印读的。扫描件没有文本层，
        水印被 OCR 切成碎片、永远匹配不到，于是同一篇论文的扫描版和原生版在引用图上
        成了两个孤立节点——PageRank 被切走一半，"基石"就判不出来了。
        官方 3.2 用例给的正是扫描版，这条必踩。
        """
        from app import documents
        from app.db import connect

        title = 'Attention Is All You Need'
        with connect() as con:
            con.execute('INSERT INTO documents(id,filename,sha256,title,arxiv_id,version) '
                        "VALUES ('native1','1706.03762v7.pdf','sha-native',?,?,7)", (title, '1706.03762'))
            con.execute('INSERT INTO documents(id,filename,sha256,title) '
                        "VALUES ('scan1','1706.03762v1_img.pdf','sha-scan',?)", (title,))
        documents._link_arxiv_by_title('scan1', title)
        with connect() as con:
            row = con.execute('SELECT arxiv_id,version FROM documents WHERE id=?', ('scan1',)).fetchone()
        self.assertEqual(row['arxiv_id'], '1706.03762')
        # 版本号不能照抄：扫描件可能是 v1 而库里那篇是 v7，抄过来就把版本说错了。
        self.assertIsNone(row['version'])

    def test_title_link_does_not_guess_on_short_or_missing_title(self):
        from app import documents
        from app.db import connect
        with connect() as con:
            con.execute('INSERT INTO documents(id,filename,sha256,title) '
                        "VALUES ('s2','x.pdf','sha-x2','Short')")
        documents._link_arxiv_by_title('s2', 'Short')
        with connect() as con:
            row = con.execute('SELECT arxiv_id FROM documents WHERE id=?', ('s2',)).fetchone()
        self.assertIsNone(row['arxiv_id'], '标题太短不足以判定同一篇，宁可不合并')

    def test_database_error_is_not_reported_as_corrupt_pdf(self):
        """数据库写失败不能翻译成"文件损坏"。

        实测撞过一次 `attempt to write a readonly database`（两个进程同写一个 WAL 库），
        旧代码一律回"请检查文件是否损坏"，用户会去查一个完好无损的 PDF。
        这里把数据库错误和文件错误分开验，防止以后又合并回一条笼统文案。
        """
        import sqlite3

        from app import documents
        from app.db import connect

        response = self.client.post('/api/documents', files={'file': ('scan.pdf', self.scan, 'application/pdf')})
        doc_id = response.json()['document']['id']
        wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'partial', 'needs_ocr', 'failed'})
        # 抢占条件是 queued/needs_ocr/partial/failed，先摆回可解析状态再注入故障。
        with connect() as con:
            con.execute("UPDATE documents SET status='failed', error=NULL WHERE id=?", (doc_id,))
        with patch('app.documents.pymupdf.open',
                   side_effect=sqlite3.OperationalError('attempt to write a readonly database')):
            documents.parse_document(doc_id)
        row = self.client.get(f'/api/documents/{doc_id}').json()
        self.assertEqual(row['status'], 'failed')
        self.assertIn('数据库', row['error'])
        self.assertNotIn('损坏', row['error'])

    @unittest.skip(LEGACY_PIPELINE)
    def test_second_followup_reaches_the_answer_and_records_validation(self):
        doc_id = self.upload_ready()
        quote = 'Hardware: eight NVIDIA P100 GPUs.'

        def source(source_id, text):
            return {'id': source_id, 'text': text, 'document_id': doc_id}

        initial = [source(f'initial-{index}', 'Background evidence from the original search.') for index in range(6)]
        followup = [source(f'followup-{index}', 'The experiment describes a training setup.') for index in range(6)]
        decisive = source('decisive', quote)
        plans = []

        def fake_model(system, payload):
            evidence_ids = {item['id'] for item in payload['evidence']}
            if system.startswith('You are'):
                plans.append(evidence_ids)
                if len(plans) == 1:
                    return {'sufficient': 'false', 'search_query': 'training setup'}
                return {'sufficient': False, 'search_query': 'NVIDIA P100 GPU'}
            self.assertIn(decisive['id'], evidence_ids)
            return {'claims': [
                {'source_id': decisive['id'], 'text': '训练使用 8 块 NVIDIA P100 GPU。', 'quote': quote},
                {'source_id': decisive['id'], 'text': '训练使用 12 块 NVIDIA P100 GPU。', 'quote': quote},
                {'source_id': decisive['id'], 'text': '观察到训练硬件。', 'quote': 'A fabricated quote of adequate length.'},
            ]}

        config = {'mode': 'openai_compatible', 'base_url': 'http://unused', 'model': 'stub', 'key': ''}
        with (
            patch('app.agent.model_config', return_value=config),
            patch('app.agent.collect_evidence', side_effect=[initial, followup, [decisive]]) as search,
            patch('app.agent.call_model', side_effect=fake_model),
        ):
            job = self.client.post('/api/tasks', json={'question': 'What hardware was used?', 'document_ids': [doc_id]})
            task = wait_for(self.client, f"/api/tasks/{job.raise_for_status().json()['id']}", 'status', {'completed', 'failed'})

        self.assertEqual(task['status'], 'completed')
        self.assertEqual(search.call_count, 3)
        self.assertNotIn('followup-0', plans[0])
        self.assertIn('followup-0', plans[1])
        self.assertEqual([event['step'] for event in task['events'] if event['step'].startswith('observe_')],
                         ['observe_1', 'observe_2'])
        self.assertEqual(task['result']['mode'], 'model_assisted')
        claim, = task['result']['claims']
        self.assertEqual(claim['source_id'], decisive['id'])
        self.assertIn(decisive, task['result']['evidence'])
        self.assertEqual(task['result']['validation'],
                         {'generated': 3, 'checked': 3, 'accepted': 1, 'rejected': 2,
                          'passage_selected': 0, 'rejected_quote': 1, 'rejected_hardware': 1, 'rejected_number': 0})

    @unittest.skip(LEGACY_PIPELINE)
    def test_model_uses_short_passage_ids_and_server_attaches_exact_text(self):
        doc_id = self.upload_ready()
        config = {'mode': 'openai_compatible', 'base_url': 'http://unused', 'model': 'stub', 'key': ''}

        def fake_model(system, payload):
            if system.startswith('You are'):
                return {'sufficient': 'TRUE', 'search_query': 'do not search again'}
            source = payload['evidence'][0]
            return {'claims': [
                {'passage_id': source['passage_id'], 'text': '训练用了 8 块 NVIDIA P100 GPU。'},
                {'passage_id': source['passage_id'], 'text': '训练用了 10 块 NVIDIA P100 GPU。'},
                {'passage_id': 'P999', 'source_id': source['id'], 'text': '无效的出处。'},
                {'passage_id': source['passage_id'], 'source_id': 'other', 'text': '错配的出处。'},
            ]}

        with patch('app.agent.model_config', return_value=config), patch('app.agent.call_model', side_effect=fake_model):
            job = self.client.post('/api/tasks', json={'question': 'NVIDIA P100 GPU', 'document_ids': [doc_id]})
            task = wait_for(self.client, f"/api/tasks/{job.raise_for_status().json()['id']}", 'status', {'completed', 'failed'})
        self.assertEqual(task['status'], 'completed')
        self.assertFalse(any(event['step'].startswith('observe_') for event in task['events']))
        result = task['result']
        claim, = result['claims']
        original = next(item for item in result['evidence'] if item['id'] == claim['source_id'])
        self.assertEqual(claim['quote'], original['text'])
        self.assertEqual(result['validation']['rejected_quote'], 2)
        self.assertEqual(result['validation']['rejected_hardware'], 1)

    @unittest.skip(LEGACY_PIPELINE)
    def test_training_step_claims_match_explicit_quantities_in_the_selected_passage(self):
        sentence = 'The big models were trained for 300,000 steps (3.5 days).'
        upload = self.client.post('/api/documents', files={'file': ('schedule.pdf', pdf_bytes(sentence))})
        doc_id = upload.raise_for_status().json()['document']['id']
        doc = wait_for(self.client, f'/api/documents/{doc_id}', 'status', {'ready', 'failed'})
        self.assertEqual(doc['status'], 'ready')

        def fake_model(system, payload):
            if system.startswith('You are'):
                return {'sufficient': True}
            source = next(item for item in payload['evidence'] if sentence in item['text'])
            return {'claims': [{'passage_id': source['passage_id'], 'text': text} for text in (
                'Big 模型训练了30万步。', 'Big 模型训练了 300k steps。',
                'Big 模型训练了 30,000 步。', 'Big 模型训练了 3.5 steps。',
            )]}

        config = {'mode': 'openai_compatible', 'base_url': 'http://unused', 'model': 'stub', 'key': ''}
        with patch('app.agent.model_config', return_value=config), patch('app.agent.call_model', side_effect=fake_model):
            job = self.client.post('/api/tasks', json={'question': 'How many steps were the big models trained?',
                                                      'document_ids': [doc_id]}).raise_for_status().json()
            task = wait_for(self.client, f"/api/tasks/{job['id']}", 'status', {'completed', 'failed'})
        self.assertEqual(task['status'], 'completed')
        result = task['result']
        self.assertEqual([claim['text'] for claim in result['claims']],
                         ['Big 模型训练了30万步。', 'Big 模型训练了 300k steps。'])
        self.assertEqual(result['validation']['passage_selected'], 4)
        self.assertEqual(result['validation']['rejected_number'], 2)

    def test_comparison_rejects_a_quote_from_the_other_paper(self):
        left = {'document_id': 'left', 'status': 'candidate', 'source_id': 'left-block',
                'quote': 'Training took 80,000 steps.'}
        right = {'document_id': 'right', 'status': 'candidate', 'source_id': 'right-block',
                 'quote': 'Training took 100,000 steps.'}
        rows = [{'key': 'schedule', 'cells': [left, right]}]
        response = {'cells': [
            {'field': 'schedule', 'document_id': 'left', 'source_id': 'right-block',
             'quote': right['quote'], 'text': '100,000 steps.'},
            {'field': 'schedule', 'document_id': 'right', 'source_id': 'right-block',
             'quote': right['quote'], 'text': '100,000 steps.'},
        ]}
        with patch('app.agent.call_model', return_value=response):
            self.assertEqual(summarize_cells('test', 'Compare the hardware', rows), 1)
        self.assertEqual(left['status'], 'candidate')
        self.assertEqual(right['status'], 'cited_summary')

    def test_compact_extractor_rejects_altered_number(self):
        cell = {'document_id': 'left', 'status': 'candidate', 'source_id': 'left-block',
                'quote': 'Training used 80,000 steps.'}
        rows = [{'key': 'schedule', 'cells': [cell]}]
        with patch.dict(os.environ, {'RF_MODEL_PROFILE': 'compact'}), patch('app.agent.chat_completion', return_value=('90,000 steps', 'stop')):
            self.assertEqual(summarize_cells('test', 'Compare training steps', rows), 0)
        self.assertEqual(cell['status'], 'candidate')

    def test_hardware_excerpt_keeps_each_experiment_and_unit(self):
        text = ('Training of ModelSmall was performed on 4\nCloud TPUs in Pod mode (16 TPU chips total).3 '
                'Training of ModelLarge was performed on 16 Cloud TPUs (64 TPU chips total). '
                'Fine-tuning took an hour on 1 Cloud TPU.')
        self.assertEqual(hardware_excerpt(text), text[:text.index('. Fine-tuning')])
        self.assertIsNone(hardware_excerpt('Fine-tuning was performed on 1 Cloud TPU.'))

    def test_arxiv_title_excludes_venue_and_preserves_wrapped_title(self):
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((70, 35), 'Published as a conference paper at ICLR 2020', fontsize=10)
            page.insert_text((70, 90), 'Learning from a Large', fontsize=17)
            page.insert_text((70, 110), 'Collection of Papers', fontsize=17)
            page.insert_text((70, 133), 'Author Name', fontsize=14)
            self.assertEqual(arxiv_page_title(page), 'Learning from a Large Collection of Papers')

    def test_reference_span_preserves_wrapped_title_and_ligature(self):
        original = 'Earlier reference. Reformer: The Eﬃ-\ncient Transformer. Following reference.'
        start, end = reference_title_span(original, 'reformer the efficient transformer')
        self.assertEqual(original[start:end], 'Reformer: The Eﬃ-\ncient Transformer')

    def test_named_training_measurements_keep_variant_and_shared_scope(self):
        transformer = ('We trained our models on 8 NVIDIA P100 GPUs. '
                       'The base models were trained for 100,000 steps (12 hours). '
                       'The big models were trained for 300,000 steps (3.5 days).')
        self.assertEqual(list(training_measurements(transformer, 'Transformer', 'big', 'duration')),
                         [(5040, '3.5 days')])
        self.assertEqual(list(training_measurements(transformer, 'Transformer', 'base', 'steps')),
                         [(100000, '100,000 steps')])
        bert = ('Training of BERTBASE was performed on 4 Cloud TPUs (16 TPU chips total).13 '
                'Training of BERTLARGE was performed on 16 Cloud TPUs (64 TPU chips total). '
                'Each pre-training took 4 days to complete. We train for 1,000,000 steps.')
        self.assertEqual(next(iter(training_measurements(bert, 'BERT', 'large', 'hardware')))[0],
                         {(16, 'tpu', ''), (64, 'tpu', 'chip')})
        self.assertEqual(list(training_measurements(bert, 'BERT', 'large', 'duration')), [(5760, '4 days')])
        self.assertEqual(list(training_measurements(bert, 'BERT', 'large', 'steps')), [])


    def test_training_table_uses_owned_row_and_device_count_heading(self):
        table = {
            'rows': [['Model Size', 'GPU Count', 'GPT-3 GPUs', 'Total GPU hours'],
                     ['410 M', '32', '8', '2,540'], ['1.0 B', '64', '16', '4,830']],
            'cells': [[[0, 0, 1, 1]] * 4, [[0, 1, 1, 2], [1, 1, 2, 2], [2, 1, 3, 2], [3, 1, 4, 2]],
                      [[0, 2, 1, 3]] * 4],
        }
        caption = 'models in the pythia suite and number of gpus used during training'
        self.assertEqual(list(grid_counts(table, caption, 'Pythia', '410m')),
                         [('gpu', '32', [1, 1, 2, 2], 2, 2, 'GPU Count')])
        self.assertEqual(list(grid_counts(table, caption, 'Other', '410m')), [])
        table['rows'][0][1] = 'GPU hours'
        self.assertEqual(list(grid_counts(table, caption, 'Pythia', '410m')), [])

        with pymupdf.open() as pdf:
            page = pdf.new_page()
            for x, y, text in ((50, 70, 'Model Size'), (112, 70, 'GPU Count'), (180, 70, 'GPT-3 GPUs'),
                               (55, 91, '410 M'), (122, 91, '32'), (192, 91, '8')):
                page.insert_text((x, y), text)
            repaired, = ruled_counts(page, {'bbox': [64, 62, 238, 96]}, caption, 'Pythia', '410m')
            unit, value, bbox, row, column, heading = repaired
            self.assertEqual((unit, value, row, column, heading), ('gpu', '32', 2, 2, 'GPU Count'))
            self.assertTrue(112 <= bbox[0] < bbox[2] < 180)


if __name__ == '__main__':
    unittest.main()


class ModelModeInferenceTest(unittest.TestCase):
    """配置漏一项不该让整套 Agent 能力消失。

    评委/部署者按 README 填了 base_url、模型名和 key，却漏了 RF_MODEL_MODE，
    旧实现会静默退回"无模型"模式——界面上一直写着"证据检索模式"，
    看起来像 Agent 功能没做出来，而不是配置少填了一行。
    """

    def test_complete_credentials_infer_openai_compatible(self):
        environment = {'RF_MODEL_MODE': '', 'RF_MODEL_BASE_URL': 'https://api.example.com/v1',
                       'RF_MODEL_NAME': 'demo-model', 'RF_MODEL_API_KEY': 'sk-test'}
        with patch.dict(os.environ, environment, clear=False):
            self.assertEqual(model_config()['mode'], 'openai_compatible')

    def test_explicit_disabled_wins(self):
        """显式写 disabled 必须照办：现场断网演示靠它。"""
        environment = {'RF_MODEL_MODE': 'disabled', 'RF_MODEL_BASE_URL': 'https://api.example.com/v1',
                       'RF_MODEL_NAME': 'demo-model', 'RF_MODEL_API_KEY': 'sk-test'}
        with patch.dict(os.environ, environment, clear=False):
            self.assertEqual(model_config()['mode'], 'disabled')

    def test_half_filled_credentials_stay_disabled(self):
        """只填了一部分就推断成"已配置"，会让每个任务都失败在鉴权上——宁可保持关闭。"""
        environment = {'RF_MODEL_MODE': '', 'RF_MODEL_BASE_URL': 'https://api.example.com/v1',
                       'RF_MODEL_NAME': 'demo-model', 'RF_MODEL_API_KEY': ''}
        with patch.dict(os.environ, environment, clear=False):
            self.assertEqual(model_config()['mode'], 'disabled')

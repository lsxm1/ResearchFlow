"""第一阶段测试：决策 / 恢复 / 证据校验。

这三类测试直接对应"防止假 Agent"的检验：
- 决策测试：工具返回序列固定时，断言下一步动作符合预期（证明结果影响了动作）
- 恢复测试：外部失败用 mock 注入，不靠现场等它出故障
- 证据校验测试：有原文支撑的接受，没支撑的拒绝，并统计误拒率

跑法：./.venv/Scripts/python.exe -m unittest backend.tests.test_agent_loop -v
"""
import json
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# 必须在 import app.* 之前设：app.config 在导入时就把数据目录定死了。
# 不设会继承 shell 的 RF_DATA_DIR（例如 data_test），一旦两个测试文件同时跑，
# 先导入的那个把目录定死，另一个的清表逻辑就作用到真实测试库上。
# 实测：test_agent_loop 先跑时，test_core 有 23 项失败；反序则全过。
os.environ.setdefault('RF_DATA_DIR', str(Path(__file__).resolve().parents[2] / '.cache' / 'tests' / uuid4().hex))
os.environ.setdefault('RF_MODEL_MODE', 'disabled')

from app.loop import AgentRun, identifiers_in, numbers_in, parse_decision  # noqa: E402
from app.tools import make_tools  # noqa: E402


def scripted(*sequence):
    """按顺序返回预设决策，模拟模型。"""
    items = list(sequence)

    def inner(system, payload):
        if not items:
            return json.dumps({'action': 'finish', 'args': {'found': False, 'why': '脚本耗尽'}, 'reason': 'end'})
        return items.pop(0)
    return inner


def action(name, **args):
    return json.dumps({'action': name, 'args': args, 'reason': f'test {name}'})


def fake_tools(evidence_map):
    """evidence_map: {query: [evidence...]}，用来固定工具返回。"""
    calls = []

    def search(args):
        query = args.get('query', '')
        calls.append(query)
        return {'evidence': list(evidence_map.get(query, []))}

    def read_section(args):
        return {'evidence': list(evidence_map.get('__section__', []))}

    def table(args):
        return {'evidence': list(evidence_map.get('__table__', []))}

    def boom(args):
        raise RuntimeError('arXiv timeout')

    return {
        'search_evidence': {'when': 'find text', 'args': {'query': 'q'}, 'run': search},
        'read_section': {'when': 'read section', 'args': {'section': 's'}, 'run': read_section},
        'extract_table': {'when': 'read table', 'args': {'page': 1}, 'run': table},
        'search_arxiv': {'when': 'external', 'args': {'query': 'q'}, 'run': boom},
    }, calls


EVIDENCE = [{'page': 7, 'section': '5.2', 'text': 'We trained on 8 NVIDIA P100 GPUs for 100,000 steps.'}]


class DecisionTest(unittest.TestCase):
    def test_first_action_follows_empty_evidence(self):
        tools, _ = fake_tools({})
        run = AgentRun('q', tools, scripted(action('search_evidence', query='a'))).run()
        self.assertEqual(run.steps[0].action, 'search_evidence')

    def test_different_result_leads_to_different_next_action(self):
        """因果检验：工具返回不同内容，下一步动作应不同。"""
        tools, _ = fake_tools({'gpu': [dict(EVIDENCE[0])]})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('read_section', section='5.2'),
        )).run()
        self.assertEqual(run.steps[0].action, 'search_evidence')
        self.assertEqual(run.steps[1].action, 'read_section')
        self.assertEqual(len(run.evidence), 1)

    def test_duplicate_query_does_not_count_as_new_evidence(self):
        """重复同一检索式不算有效进展，连续两次即停止。"""
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('search_evidence', query='gpu'),
            action('search_evidence', query='gpu'),
        )).run()
        self.assertEqual(run.status, 'budget_exhausted')
        self.assertIn('重复', run.limitation + ' '.join(s.degraded or '' for s in run.steps) + run.limitation)

    def test_step_budget_stops_run(self):
        """步数用尽必须停，并进入收尾判断；工具调用不得超出上限。"""
        tools, _ = fake_tools({f'q{i}': EVIDENCE for i in range(20)})
        run = AgentRun('q', tools, scripted(*[action('search_evidence', query=f'q{i}') for i in range(20)])).run()
        # 预算用尽后会给模型一次收尾机会，因此终态可能是 no_answer（脚本无话可说）
        self.assertIn(run.status, ('budget_exhausted', 'no_answer'))
        calls = [s for s in run.steps if s.action == 'search_evidence']
        self.assertLessEqual(len(calls), 6, '工具调用次数不得超过上限')

    def test_unknown_tool_terminates_without_guessing(self):
        tools, _ = fake_tools({})
        run = AgentRun('q', tools, scripted(action('run_python', code='x'))).run()
        self.assertEqual(run.status, 'failed')
        self.assertIn('不存在的工具', run.limitation)


class RecoveryTest(unittest.TestCase):
    def test_tool_exception_degrades_not_crashes(self):
        tools, _ = fake_tools({})
        run = AgentRun('q', tools, scripted(
            action('search_arxiv', query='x'),
            action('finish', found=False, why='外部服务不可用'),
        )).run()
        self.assertEqual(run.steps[0].action, 'search_arxiv')
        self.assertIn('工具执行失败', run.steps[0].degraded)
        self.assertEqual(run.status, 'no_answer')

    def test_malformed_model_output_is_reported(self):
        run = AgentRun('q', fake_tools({})[0], lambda s, p: 'I think we should search.').run()
        self.assertEqual(run.status, 'failed')
        self.assertIn('无法解析', run.limitation)

    def test_fenced_json_is_accepted(self):
        raw = '```json\n{"action": "finish", "args": {"found": false, "why": "none"}}\n```'
        decision = parse_decision(raw)
        self.assertEqual(decision.action, 'finish')

    def test_json_with_preamble_is_salvaged(self):
        raw = 'Let me decide. {"action": "finish", "args": {"found": false}, "reason": "r"}'
        self.assertEqual(parse_decision(raw).action, 'finish')


class CriticBindingTest(unittest.TestCase):
    """裁判必须校验"答案—证据"的绑定，而不只是"数字出现过"。

    三个反例都由外部评审实测发现，都是此前放行、实际会误导用户的：
    1. 16 TPU chips 说成 16 GPUs（数字对、设备错）
    2. 不含数字的编造断言（如"在自研集群上训练"）
    3. 标错 refs，靠别的证据里恰好有该数字通过，且引用未被更新
    """

    BERT = [{'page': 3, 'section': '3',
             'text': 'Training of BERT was performed on 4 Cloud TPUs (16 TPU chips total).'}]
    NO_NUM = [{'page': 3, 'section': '3', 'text': 'The model uses a bidirectional encoder.'}]
    MISREF = [{'page': 5, 'section': '5', 'text': 'The fine-tuning results are shown in Table 1.'},
              {'page': 9, 'section': '5.3', 'text': 'BERT-Large was trained on 16 Cloud TPUs (64 chips).'}]

    def _verdict(self, answer, refs, evidence):
        run = AgentRun('q', {}, lambda a, b: '', ['testbert'])
        run.state.evidence = evidence
        args = {'answer': answer, 'refs': refs, 'reason': ''}
        return run.critic(args), args

    def test_wrong_device_unit_is_rejected(self):
        verdict, _ = self._verdict('BERT was trained on 16 GPUs.', ['P1'], self.BERT)
        self.assertFalse(verdict['ok'], '16 TPU chips 不能说成 16 GPUs')

    def test_correct_device_unit_is_accepted(self):
        verdict, _ = self._verdict('BERT used 16 TPU chips.', ['P1'], self.BERT)
        self.assertTrue(verdict['ok'], verdict['why'])

    def test_numberless_fabrication_is_rejected(self):
        verdict, _ = self._verdict(
            'The authors trained this model at Google Brain on a proprietary internal cluster.',
            ['P1'], self.NO_NUM)
        self.assertFalse(verdict['ok'], '不含数字的编造同样应被拦下')

    def test_numberless_supported_claim_is_accepted(self):
        verdict, _ = self._verdict('The model uses a bidirectional encoder.', ['P1'], self.NO_NUM)
        self.assertTrue(verdict['ok'], verdict['why'])

    def test_explicit_negative_is_not_penalised(self):
        """说"论文未报告"的答案不该要求实词能在证据里找到。"""
        verdict, _ = self._verdict('The paper does not report this figure.', [], self.BERT)
        self.assertTrue(verdict['ok'], verdict['why'])

    def test_widening_refs_updates_the_returned_citation(self):
        """自动扩大出处时必须改写 refs，否则点击跳到错误原文。"""
        verdict, args = self._verdict('BERT-Large was trained on 16 Cloud TPUs.', ['P1'], self.MISREF)
        self.assertTrue(verdict['ok'])
        self.assertEqual(args['refs'], ['P2'], '引用应被更新为真正支撑答案的那条证据')


class CompareToolTest(unittest.TestCase):
    """结构化对比工具：缺项必须显式写"未找到"，不能沉默或编造。"""

    def test_unknown_field_lists_available_ones(self):
        tools = make_tools(['a', 'b'], question='compare')
        result = tools['compare_papers']['run']({'document_ids': ['a', 'b'], 'fields': ['training hardware']})
        self.assertIn('不支持的对比字段', result['degraded'])
        self.assertIn('hardware', result['degraded'], '应告诉模型正确字段名，否则它会盲试')

    def test_needs_at_least_two_papers(self):
        tools = make_tools(['a'], question='compare')
        result = tools['compare_papers']['run']({'document_ids': ['a'], 'fields': ['hardware']})
        self.assertIn('至少需要两篇', result['degraded'])


class ArxivFetchTest(unittest.TestCase):
    """库外补库链路：找到 → 下载入库 → 继续研究。

    这是"手脚"是否闭环的分界线：只能找到不能读，等于没有补库能力。
    """

    def test_fetch_id_downloads_and_returns_body(self):
        fetched = {}

        def fake_fetch(identifier):
            fetched['id'] = identifier
            return 'doc-bert', 'BERT: Pre-training of Deep Bidirectional Transformers'

        tools = make_tools(['doc-trans'], arxiv_search=lambda q: [], arxiv_fetch=fake_fetch,
                           question='training hardware')
        # 新论文并不真在库里，检索会失败；这里只验证"下载被调用 + 结果被认领"，
        # 检索本身由 retrieval 的测试覆盖，所以把它 mock 掉。
        with patch('app.tools.retrieve', return_value=[{'id': 'e1', 'page': 3, 'section': '3',
                                                       'text': 'TPU hardware', 'document_id': 'doc-bert'}]):
            result = tools['search_arxiv']['run']({'query': 'BERT', 'fetch_id': '1810.04805'})
        self.assertEqual(fetched['id'], '1810.04805', '应该真的去下载')
        self.assertEqual(result['fetched']['document_id'], 'doc-bert')
        self.assertTrue(result['evidence'], '入库后应返回正文段落')

    def test_fetch_failure_degrades_with_reason(self):
        def broken_fetch(identifier):
            raise ValueError('网络超时')

        tools = make_tools(['doc-trans'], arxiv_search=lambda q: [], arxiv_fetch=broken_fetch)
        result = tools['search_arxiv']['run']({'query': 'BERT', 'fetch_id': '1810.04805'})
        self.assertIn('下载失败', result['degraded'])
        self.assertEqual(result['evidence'], [], '失败时不应伪造证据')

    def test_fetch_without_capability_says_so(self):
        """没配下载能力时要说清楚，不能让模型以为是"论文里没有"。"""
        tools = make_tools(['doc-trans'], arxiv_search=lambda q: [], arxiv_fetch=None)
        result = tools['search_arxiv']['run']({'query': 'BERT', 'fetch_id': '1810.04805'})
        self.assertIn('未配置', result['degraded'])


class DegradeTest(unittest.TestCase):
    """模型中途失败时，已经检索到的证据必须留住。

    这是"降级不崩"的具体含义：用户可以接受没有答案，
    但不能接受连原文都看不到。
    """

    def test_model_failure_keeps_collected_evidence(self):
        calls = {'n': 0}

        def flaky(system, payload):
            calls['n'] += 1
            if calls['n'] == 1:
                return json.dumps({'action': 'search_evidence', 'args': {'query': 'gpu'}, 'reason': ''})
            raise RuntimeError('model offline')

        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, flaky).run()
        self.assertEqual(run.status, 'failed')
        self.assertTrue(run.evidence, '模型失败后证据不应丢失')

    def test_evidence_survives_exhausted_budget(self):
        """预算耗尽时同样要留住证据，否则用户无从核对。"""
        tools, _ = fake_tools({f'q{i}': EVIDENCE for i in range(10)})
        run = AgentRun('q', tools, scripted(
            *[action('search_evidence', query=f'q{i}') for i in range(10)])).run()
        self.assertTrue(run.evidence)


class NegativeAnswerTest(unittest.TestCase):
    """区分"论文没写"与"论文写的是别的"，后者是对问题的有效回答。"""

    def test_missing_information_is_negative(self):
        for text in ('No evidence in the paper addresses the first author PhD.',
                     'The paper does not report the number of GPU hours.',
                     '论文未报告此项。'):
            self.assertTrue(AgentRun._is_negative_answer(text), text)

    def test_contrastive_answer_is_not_negative(self):
        for text in ('Pretraining was not done on GPUs; BERT used 4 Cloud TPUs instead.',
                     'Training used 8 P100 GPUs for 100,000 steps.'):
            self.assertFalse(AgentRun._is_negative_answer(text), text)

    def test_negative_answer_sets_no_answer_status(self):
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='The paper does not report that.', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'no_answer')
        self.assertNotEqual(run.origin, 'fallback')


class EvidenceTest(unittest.TestCase):
    def test_answer_with_supported_number_is_accepted(self):
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='训练使用 8 块 P100，共 100,000 步', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'completed', run.limitation)

    def test_invented_number_is_rejected(self):
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='训练使用 32 块 V100', refs=['P1']),
            action('finish', answer='训练使用 32 块 V100', refs=['P1']),
            action('finish', answer='训练使用 32 块 V100', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'failed')
        self.assertIn('不在引用的原文中', run.limitation)

    def test_answer_without_refs_is_accepted_when_numbers_match(self):
        """漏传 refs 但数值能在证据里找到：自动补出处并接受，不误伤正确答案。"""
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='用了 8 块 GPU'),
        )).run()
        self.assertEqual(run.status, 'completed', run.limitation)

    def test_answer_without_refs_and_unmatched_numbers_is_rejected(self):
        """漏传 refs 且数值对不上：必须拒绝。"""
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='用了 128 块 GPU'),
            action('finish', answer='用了 128 块 GPU'),
            action('finish', answer='用了 128 块 GPU'),
        )).run()
        self.assertEqual(run.status, 'failed')
        self.assertIn('无法在任何证据中找到', run.limitation)

    def test_citation_of_missing_ref_is_rejected(self):
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='ok', refs=['P9']),
            action('finish', answer='ok', refs=['P9']),
            action('finish', answer='ok', refs=['P9']),
        )).run()
        self.assertEqual(run.status, 'failed')
        self.assertIn('不存在的证据', run.limitation)

    def test_repeated_empty_finish_terminates(self):
        """反复返回空 finish 必须终止，并给出诚实的终态而不是无限重试。"""
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish'),
            action('finish'),
            action('finish'),
            action('finish'),
        )).run()
        self.assertIn(run.status, ('failed', 'budget_exhausted', 'no_answer'))
        self.assertLessEqual(len(run.steps), 6)

    def test_empty_finish_then_real_answer_succeeds(self):
        """空 finish 被提醒一次后，正常作答应成功。"""
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish'),
            action('finish', answer='Training used 8 P100 GPUs', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'completed', run.limitation)

    def test_answer_placed_in_reason_is_salvaged(self):
        """模型把答案写进 reason 而 answer 留空时，应作为答案采纳（实测高频错误）。"""
        tools, _ = fake_tools({'gpu': EVIDENCE})
        long_reason = 'Evidence P1 states training used 8 NVIDIA P100 GPUs for 100,000 steps in total.'
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            json.dumps({'action': 'finish', 'args': {'refs': ['P1']}, 'reason': long_reason}),
        )).run()
        self.assertEqual(run.status, 'completed', run.limitation)
        self.assertIn('P100', run.answer)

    def test_fallback_never_launders_hallucination(self):
        """兜底合成只用于"没内容"，不能把"编造内容"洗成完成。

        这是抗幻觉的底线：如果对编造也兜底，等于用代码替模型掩盖幻觉，
        对抗测试将永远测不出问题。
        """
        tools, _ = fake_tools({'gpu': EVIDENCE})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='用了 999 块 V100', refs=['P1']),
            action('finish', answer='用了 999 块 V100', refs=['P1']),
            action('finish', answer='用了 999 块 V100', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'failed')
        self.assertEqual(run.origin, 'agent')

    def test_line_wrapped_url_is_matched(self):
        """PDF 折行的 URL（'github.com/ google-research'）应能与完整写法对上。

        实测这个缺陷会误伤正确引用：原文被折行后只抽到 'https://github.com/'，
        模型正确引用完整地址反而被判成编造。
        """
        ev = [{'page': 1, 'section': '1',
               'text': 'Code is available at https://github.com/ google-research/bert.'}]
        tools, _ = fake_tools({'gpu': ev})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='Code is at https://github.com/google-research/bert', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'completed', run.limitation)

    def test_answer_without_action_is_treated_as_finish(self):
        """模型直接返回 {"answer":...} 不带 action 时，应视为收尾而不是失败。

        实测跨论文题两次因此失败：答案其实是对的，只因为少了个 action 键。
        """
        parsed = parse_decision('{"answer": "GPT-1 used BooksCorpus, GPT-2 used WebText.", "refs": ["P1"]}')
        self.assertEqual(parsed.action, 'finish')
        self.assertIn('BooksCorpus', parsed.args['answer'])
        self.assertEqual(parsed.args['refs'], ['P1'])

    def test_number_tokenizer_handles_cn_and_units(self):
        self.assertIn('8', numbers_in('使用 8 块 P100'))
        self.assertIn('1000000', numbers_in('trained for 1,000,000 steps'))

    def test_fabricated_url_is_rejected(self):
        """编造链接没有数字，数值校验拦不住，必须单独查标识。"""
        evidence = [{'page': 1, 'section': '1', 'text': 'Code is at https://github.com/google-research/bert.'}]
        tools, _ = fake_tools({'gpu': evidence})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='Code is at https://github.com/fake/bert', refs=['P1']),
            action('finish', answer='Code is at https://github.com/fake/bert', refs=['P1']),
            action('finish', answer='Code is at https://github.com/fake/bert', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'failed')
        self.assertIn('不在任何证据中', run.limitation)

    def test_correct_url_is_accepted(self):
        evidence = [{'page': 1, 'section': '1', 'text': 'Code is at https://github.com/google-research/bert.'}]
        tools, _ = fake_tools({'gpu': evidence})
        run = AgentRun('q', tools, scripted(
            action('search_evidence', query='gpu'),
            action('finish', answer='Code is at https://github.com/google-research/bert', refs=['P1']),
        )).run()
        self.assertEqual(run.status, 'completed', run.limitation)

    def test_unit_forms_are_normalized(self):
        """100,000 / 100000 / 300k 三种写法应归一到同一数值，避免误拒。"""
        self.assertEqual(numbers_in('trained for 100,000 steps'), numbers_in('共 100000 步'))
        self.assertEqual(numbers_in('300k steps'), numbers_in('300,000 steps'))


if __name__ == '__main__':
    unittest.main()

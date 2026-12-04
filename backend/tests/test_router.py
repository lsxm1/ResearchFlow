"""任务路由的测试。

要守住的边界：
1. 模型给出的角色不合法/调用失败时，必须退回关键词规则并**如实标注来源**，
   不能把规则结果说成"模型判断"；
2. 角色只影响提示词头部，不影响工具集合——判错角色不能让任务做不了；
3. 没有角色时渲染结果与没有路由层时逐字一致。
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import prompts, router  # noqa: E402
from app.loop import AgentRun  # noqa: E402

TOOLS = {'search_evidence': {'when': '查找正文', 'args': {'query': 'str'}}}


class RuleRouteTest(unittest.TestCase):
    def test_comparison_question(self):
        self.assertEqual(router.rule_route('Compare the training setup of Transformer and BERT'),
                         'comparator')
        self.assertEqual(router.rule_route('这两篇论文的硬件有什么区别'), 'comparator')

    def test_lineage_question(self):
        self.assertEqual(router.rule_route('Who cited Attention Is All You Need later?'),
                         'cartographer')
        self.assertEqual(router.rule_route('这篇论文留下的开放问题后来解决了吗'), 'cartographer')

    def test_default_is_scout(self):
        self.assertEqual(router.rule_route('How many TPU chips did BERT-Base use?'), 'scout')

    def test_comparison_beats_lineage(self):
        """'对比两篇论文各自引用了谁' 用户要的是对比结果，不能被'引用'抢走。"""
        self.assertEqual(router.rule_route('对比这两篇论文引用的工作'), 'comparator')


class RouteTest(unittest.TestCase):
    def test_model_choice_is_used(self):
        def ask(system, payload):
            return '{"role": "cartographer", "why": "asks about citations"}'
        result = router.route('anything', ask)
        self.assertEqual(result['role'], 'cartographer')
        self.assertEqual(result['source'], 'model')
        self.assertEqual(result['name'], '脉络追溯者')

    def test_invalid_role_falls_back_to_rule(self):
        def ask(system, payload):
            return '{"role": "wizard"}'
        result = router.route('Compare Transformer and BERT', ask)
        self.assertEqual(result['role'], 'comparator')
        self.assertEqual(result['source'], 'rule')

    def test_model_failure_falls_back_to_rule(self):
        def ask(system, payload):
            raise RuntimeError('model down')
        result = router.route('How many layers?', ask)
        self.assertEqual(result['role'], 'scout')
        self.assertEqual(result['source'], 'rule')

    def test_no_model_uses_rule(self):
        result = router.route('Compare GPT-1 and GPT-2')
        self.assertEqual(result['role'], 'comparator')
        self.assertEqual(result['source'], 'rule')


class RolePromptTest(unittest.TestCase):
    def test_empty_role_keeps_render_unchanged(self):
        self.assertEqual(router.role_prompt(None), '')
        run = AgentRun('q', TOOLS, lambda s, p: '')
        # 与"没有路由层"时直接调用 prompts 的结果逐字比对，不写死长度：
        # 长度常量对工具名敏感，写死会在换工具时假报错。
        plain = prompts.system_prompt(['- search_evidence: 用于查找正文；参数: query'], TOOLS.keys())
        self.assertEqual(run.system_prompt(), plain)

    def test_role_prefix_appears_and_keeps_rules(self):
        info = router.route('Compare Transformer and BERT')
        run = AgentRun('q', TOOLS, lambda s, p: '', role=info)
        text = run.system_prompt()
        self.assertTrue(text.startswith('You are acting as the 对比者 (comparator)'))
        self.assertIn('Preferred tools: compare_papers', text)
        # 规则必须还在：角色只加身份，不替换规则
        self.assertIn('THE ANSWER GOES IN "answer"', text)
        self.assertIn('You are a research agent. Choose the next action as JSON only.', text)

    def test_role_does_not_change_tools(self):
        info = router.route('Compare Transformer and BERT')
        run = AgentRun('q', TOOLS, lambda s, p: '', role=info)
        self.assertEqual(list(run.tools), list(TOOLS))


if __name__ == '__main__':
    unittest.main()

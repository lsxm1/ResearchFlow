"""任务路由：决策循环开始前，先判断这是哪一类科研任务。

官方 a 组把「Agent / 工作流编排 9%」的评分标准写成
「是否实现高可用 Agent 架构（如 Task Planning、Multi-Agent 路由与复杂任务自主拆解能力）」。
此前是一个循环挂全部工具，没有"分工"这一层——模型每步都要在一堆工具里重新判断
"我该用哪个"，这正是它偶尔选错工具的原因。

设计取舍（边界写清楚，答辩被问得住）：
1. 路由**只决定角色提示与优先工具，不删工具**。路由判断本身可能错，
   删掉工具会让一个本来能完成的任务彻底做不了；保留全部工具时，
   最坏情况是提示不够精准，而不是任务失败。
2. 路由优先让模型自己判（一次很短的调用），失败才退回关键词规则，
   并在结果里标注 role_source=model / rule，不把规则说成模型判断。
3. 角色不写死成 if/elif 分流：所有角色仍然走同一个决策循环，
   区别只是"它带着什么身份在判断"。这样不会退化成两条写死的路径。
"""
import json
import re

ROLES = {
    'scout': {
        'name': '取证者',
        'when': '在一篇或少量论文里找具体事实：数值、超参数、硬件、实验设置、引用信息',
        'focus': ['search_evidence', 'read_section', 'extract_table'],
    },
    'comparator': {
        'name': '对比者',
        'when': '两篇以上论文之间的差异：架构、训练方式、指标、参数量演进',
        'focus': ['compare_papers', 'search_evidence', 'extract_table'],
    },
    'cartographer': {
        'name': '脉络追溯者',
        'when': '引用关系、开放问题、后续论文是否解决了它',
        'focus': ['trace_lineage', 'search_evidence', 'search_arxiv'],
    },
}
DEFAULT_ROLE = 'scout'

ROUTE_PROMPT = (
    'Classify the research question into exactly one role. Reply JSON only: '
    '{"role": "scout|comparator|cartographer", "why": "one short sentence"}\n'
    '- scout: find specific facts inside one or a few papers\n'
    '- comparator: compare two or more papers across dimensions\n'
    '- cartographer: citation relations, open problems, whether later work solved them\n'
)
# 关键词只用于模型不可用时的兜底。顺序即优先级：
# "对比两篇论文引用了谁" 应该先判对比，因为用户真正要的是对比结果。
RULES = (
    ('comparator', r'\bcompare|contrast|difference|versus|\bvs\b|比较|对比|差异|区别'),
    ('cartographer', r'\bcitation|cite|reference|future work|lineage|later work|open problem|'
                     r'引用|脉络|后续|开放问题|解决了|谁接过'),
)


def rule_route(question: str) -> str:
    text = (question or '').lower()
    for role, pattern in RULES:
        if re.search(pattern, text):
            return role
    return DEFAULT_ROLE


def route(question: str, ask_model=None) -> dict:
    """返回 {'role', 'name', 'when', 'focus', 'why', 'source'}。

    ask_model 为 None 或调用失败时走规则，并如实标注来源。
    """
    role, why, source = None, '', 'rule'
    if ask_model is not None:
        try:
            raw = ask_model(ROUTE_PROMPT, {'question': question})
            data = json.loads(_strip_fence(raw))
            candidate = str(data.get('role') or '').strip().lower()
            if candidate in ROLES:
                role = candidate
                why = str(data.get('why') or '').strip()[:120]
                source = 'model'
        except Exception:  # noqa: BLE001 - 路由失败必须能继续跑
            role = None
    if role is None:
        role = rule_route(question)
        why = '按问题关键词判断' if source == 'rule' else why
    info = ROLES[role]
    return {'role': role, 'name': info['name'], 'when': info['when'],
            'focus': list(info['focus']), 'why': why, 'source': source}


def _strip_fence(text: str) -> str:
    text = (text or '').strip()
    if text.startswith('```'):
        text = text.partition('\n')[2].rsplit('```', 1)[0]
    if not text.lstrip().startswith('{'):
        start, end = text.find('{'), text.rfind('}')
        text = text[start:end + 1] if start >= 0 < end else '{}'
    return text


def role_prompt(info: dict) -> str:
    """注入决策提示词的角色段。没有路由信息时返回空串，渲染结果与原来逐字一致。"""
    if not info:
        return ''
    focus = ', '.join(info.get('focus') or [])
    return (f"You are acting as the {info.get('name')} ({info.get('role')}): {info.get('when')}.\n"
            f"Preferred tools: {focus}.\n")

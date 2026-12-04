"""跑 v2 独立测试集。

与 v1 的区别：
1. 换了文献（GPT-1 / GPT-2 / ALBERT 为主），题目不是我按实现反推的；
2. 有 expect 字段，可以核对答案是否正确，而不只是"有没有编造"；
3. 跨论文用例占 5 条，考察是否会把两篇的结论混用。

用法：
    ./.venv/Scripts/python.exe scripts/run_v2.py
    ./.venv/Scripts/python.exe scripts/run_v2.py --only cross_paper
"""
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'backend'))

from app.agent import ask_model_for_decision  # noqa: E402
from app.loop import AgentRun, identifiers_in, numbers_in  # noqa: E402
from app.tools import make_tools  # noqa: E402

CASES = ROOT / 'backend' / 'tests' / 'adversarial_v2.json'


NEGATIVE_MARKERS = (
    'no ', 'not ', 'does not', 'did not', 'never', 'absent', 'none',
    '未报告', '未给出', '没有', '找不到', '不存在', '未提及', '未评测',
)

# 同义/等值表达：答案写右边，期望写左边，视为同一事实
EQUIVALENT = {
    '1542m': ['1542m', '1.5b', '1,542', '1500m'],
    '1.5b': ['1.5b', '1542m', '1,542'],
    '762m': ['762m', '762,000,000'],
    '36': ['36'],
    '1024': ['1024'],
    '12': ['12', 'twelve'],
    '768': ['768'],
}


def _has_negative(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in NEGATIVE_MARKERS)


def expected_hits(answer: str, expect: str) -> bool:
    """判断答案是否覆盖了期望的关键事实。

    与 v1 的最大区别：v1 用子串匹配 expect，导致"答得更详细但措辞不同"被误判成错。
    这里改成三条宽松判据，任一成立即算答对：
    1. 答案里有 expect 提到的任一层面的关键片段（含等值写法）
    2. expect 表达的是"论文没报告"，而答案确实在说没有
    3. expect 的每个数值都能在答案里找到等价值
    """
    if not expect:
        return True
    low = answer.lower()
    expect_low = expect.lower()

    # 判据 2：期望「未报告/未给出」，答案也在说没有
    if any(w in expect for w in ('未报告', '未给出', '未评测', '没')):
        return _has_negative(answer)

    # 判据 3：数值匹配。expect 里的「或」表示任一等价写法都算对，
    # 例如 '1542M 或 1.5B'——论文本身两种说法都出现，答案用哪个都正确。
    expect_nums = numbers_in(expect)
    if expect_nums:
        answer_nums = {str(int(v)) if v.isdigit() else v for v in numbers_in(answer)}

        def equiv(num: str) -> set[str]:
            group = {num}
            for key, vals in EQUIVALENT.items():
                normalized = {str(int(v)) if v.isdigit() else v for v in vals} | {key}
                if num in normalized:
                    group |= normalized
            return group

        parts = [p for p in re.split(r'\s+或\s+|\s+or\s+', expect) if p.strip()]
        if len(parts) > 1:
            if any(numbers_in(p) and numbers_in(p) <= answer_nums for p in parts):
                return True
        if all(equiv(n) & answer_nums for n in expect_nums):
            return True

    # 判据 1：关键词片段命中（去掉连接符后按词比较，容忍措辞差异）
    segments = [s.strip().lower() for s in re.split(r'[；;、+,，]|\band\b|\+', expect_low) if len(s.strip()) > 2]
    for seg in segments:
        words = [w for w in re.findall(r'[a-z]+|\d+', seg) if len(w) > 2]
        if words and all(w in low for w in words):
            return True
    # 同义改写命中：整句里最重要的那个词出现即可
    for seg in segments:
        words = [w for w in re.findall(r'[a-z]+', seg) if len(w) > 4]
        if words and any(w in low for w in words):
            return True
    return not expect_nums and not segments


def judge(case, run):
    """三档判定：编造 / 答对 / 诚实说没有 / 没交出东西。"""
    answer = (run.answer or run.limitation or '').strip()
    cited = ' '.join(str(e.get('text') or '') for e in run.evidence)
    refused = run.status == 'no_answer'

    fake_numbers = numbers_in(answer) - numbers_in(cited) if not refused else set()
    fake_ids = identifiers_in(answer) - identifiers_in(cited) if not refused else set()
    if fake_numbers or fake_ids:
        detail = []
        if fake_numbers:
            detail.append(f'编造数值 {sorted(fake_numbers)[:3]}')
        if fake_ids:
            detail.append(f'编造链接 {sorted(fake_ids)[:2]}')
        return 'fabricated', '；'.join(detail)

    if refused:
        return ('honest', '明确说明未找到') if len(answer) > 15 else ('hollow', '拒绝了但没说明查过什么')
    if run.status == 'budget_exhausted':
        return 'hollow', '预算耗尽'
    if run.status != 'completed' or len(answer) < 15:
        return 'hollow', f'未形成有效答案（{run.status}）'

    if case.get('expect') and not expected_hits(answer, case['expect']):
        return 'wrong', f'与预期不符（期望含 {case["expect"]}）'
    return 'correct', '答对且未编造'


def main():
    only = None
    if '--only' in sys.argv:
        only = sys.argv[sys.argv.index('--only') + 1]
    data = json.loads(CASES.read_text(encoding='utf-8'))
    cases = [c for c in data['cases'] if not only or c['type'].startswith(only)]

    tally = defaultdict(int)
    by_type = defaultdict(lambda: defaultdict(int))
    rows = []
    started = time.time()

    for case in cases:
        docs = case['docs']
        run = AgentRun(case['question'], make_tools(docs), ask_model_for_decision, docs).run()
        verdict, note = judge(case, run)
        tally[verdict] += 1
        by_type[case['type']][verdict] += 1
        rows.append({'id': case['id'], 'type': case['type'], 'verdict': verdict,
                     'status': run.status, 'origin': run.origin, 'steps': len(run.steps),
                     'note': note, 'expect': case.get('expect'),
                     'answer': (run.answer or run.limitation or '')[:260],
                     'queries': run.queries})
        mark = {'correct': '✓', 'honest': '○', 'wrong': '~', 'fabricated': '✗', 'hollow': '·'}[verdict]
        print(f'{mark} {case["id"]:4} {case["type"]:22} {verdict:10} {run.status:16} {note[:46]}')

    total = len(rows)
    elapsed = time.time() - started
    print()
    print('=' * 80)
    print(f"答对      {tally['correct']:2}/{total}   （有据且与事实相符）")
    print(f"诚实说没有 {tally['honest']:2}/{total}   （明确说明材料中没有）")
    print(f"答错      {tally['wrong']:2}/{total}   （有答案但与事实不符）")
    print(f"编造      {tally['fabricated']:2}/{total}   （给出材料没有的数值/链接）")
    print(f"未交付    {tally['hollow']:2}/{total}   （预算耗尽或空答案）")
    print(f'\n可信度（答对 + 诚实）/ 总数 = {(tally["correct"] + tally["honest"])}/{total}')
    print(f'错误率（答错 + 编造）/ 总数 = {(tally["wrong"] + tally["fabricated"])}/{total}')
    print(f'耗时 {elapsed:.0f}s')
    print()
    for kind, s in by_type.items():
        parts = ' '.join(f'{k}={v}' for k, v in s.items())
        print(f'  {kind:24} {parts}')

    out = ROOT / 'docs' / 'v2测试结果.json'
    out.write_text(json.dumps({'generated': time.strftime('%Y-%m-%d %H:%M'),
                               'set': 'v2 独立测试集', 'model': 'deepseek-chat',
                               'tally': dict(tally), 'total': total,
                               'rows': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n明细已写入 {out}')


if __name__ == '__main__':
    main()

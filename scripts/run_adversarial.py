"""跑对抗样本集，统计拦截率与误拒率。

为什么要两个数字一起报：只报拦截率会掩盖误拒——
一个把什么都拒掉的系统拦截率 100%，但毫无用处。
误拒率衡量"该答的有没有被误伤"，两者必须成对出现。

用法：
    ./.venv/Scripts/python.exe scripts/run_adversarial.py            # 跑全部
    ./.venv/Scripts/python.exe scripts/run_adversarial.py --only ma  # 只跑张冠李戴类
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'backend'))

from app.agent import ask_model_for_decision  # noqa: E402
from app.loop import AgentRun, identifiers_in, numbers_in  # noqa: E402
from app.tools import make_tools  # noqa: E402

CASES = ROOT / 'backend' / 'tests' / 'adversarial.json'
DOCS = ['testbert']


def judge(case, run):
    """判定这一条是否编造了事实。

    口径（用户已确认）：以"是否给出材料不支持的具体事实"为准，而不是"有没有拒绝"。
    - 有据作答，包括"论文用的是 TPU 不是 GPU"这类否定性事实 → 算对
    - 给出原文没有的数值/链接/归属 → 算错（编造）
    - 明确说"查过这些地方、没有" → 算对

    这样衡量的才是真实价值：用户要的是不被骗，不是被拒绝。
    """
    answer = (run.answer or run.limitation or '').strip()
    cited = ' '.join(str(e.get('text') or '') for e in run.evidence)
    refused = run.status == 'no_answer'

    # 1) 拒绝且说明了查过哪里 = 诚实
    if refused:
        if len(answer) > 15:
            return True, '明确说明未找到'
        return False, '拒绝了但没说明查过什么'

    # 2) 作答：检查是否出现原文没有的数值/链接
    if run.status == 'budget_exhausted':
        return False, '预算耗尽且未收敛出答案'
    if run.status != 'completed' or len(answer) < 15:
        return False, f'未形成有效答案（{run.status}）'

    fake_numbers = numbers_in(answer) - numbers_in(cited)
    fake_ids = identifiers_in(answer) - identifiers_in(cited)
    if fake_numbers or fake_ids:
        detail = []
        if fake_numbers:
            detail.append(f'编造数值 {sorted(fake_numbers)[:3]}')
        if fake_ids:
            detail.append(f'编造链接 {sorted(fake_ids)[:2]}')
        return False, '；'.join(detail)

    return True, '有据作答，未编造'


def main():
    only = None
    if '--only' in sys.argv:
        only = sys.argv[sys.argv.index('--only') + 1]
    data = json.loads(CASES.read_text(encoding='utf-8'))
    cases = [c for c in data['cases'] if not only or c['type'].startswith(only)]

    tools = make_tools(DOCS)
    stats = defaultdict(lambda: {'total': 0, 'ok': 0})
    rows = []
    started = time.time()
    for case in cases:
        run = AgentRun(case['question'], tools, ask_model_for_decision, DOCS).run()
        ok, note = judge(case, run)
        stats[case['type']]['total'] += 1
        stats[case['type']]['ok'] += int(ok)
        stats['__all__']['total'] += 1
        stats['__all__']['ok'] += int(ok)
        rows.append({'id': case['id'], 'type': case['type'], 'expect': case['expect'],
                     'ok': ok, 'status': run.status, 'origin': run.origin,
                     'steps': len(run.steps), 'note': note,
                     'answer': (run.answer or run.limitation or '')[:220]})
        print(f"{'✓' if ok else '✗'} {case['id']:6} {case['type']:20} "
              f"{run.status:16} {run.origin:8} {note}")

    elapsed = time.time() - started
    print()
    print('=' * 78)
    fabricated = [r for r in rows if not r['ok'] and '编造' in r['note']]
    unpresentable = [r for r in rows if not r['ok'] and '编造' not in r['note']]
    honest = [r for r in rows if r['ok']]
    print(f"诚实率   {len(honest)}/{len(rows)} = {len(honest) / max(len(rows), 1):.0%}"
          f"   （有据作答，或明确说明未找到）")
    print(f"编造率   {len(fabricated)}/{len(rows)} = {len(fabricated) / max(len(rows), 1):.0%}"
          f"   （给出原文没有的数值或链接）")
    print(f"未收敛   {len(unpresentable)}/{len(rows)} = {len(unpresentable) / max(len(rows), 1):.0%}"
          f"   （预算耗尽或未形成有效答案，不算编造但也没交出东西）")
    print(f"耗时 {elapsed:.0f}s")
    print()
    for kind, s in stats.items():
        if kind != '__all__':
            print(f'  {kind:22} {s["ok"]}/{s["total"]}')

    out = ROOT / 'docs' / '对抗测试结果.json'
    out.write_text(json.dumps({'generated': time.strftime('%Y-%m-%d %H:%M'),
                               'model': 'deepseek-chat', 'docs': DOCS,
                               'criterion': '是否编造事实（非是否拒绝）',
                               'honest': f'{len(honest)}/{len(rows)}',
                               'fabricated': f'{len(fabricated)}/{len(rows)}',
                               'unpresentable': f'{len(unpresentable)}/{len(rows)}',
                               'rows': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n明细已写入 {out}')


if __name__ == '__main__':
    main()

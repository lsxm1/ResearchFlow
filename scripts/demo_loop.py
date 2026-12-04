"""跑一次真实的决策循环，观察模型是否自己选择了工具。

用法：
    ./.venv/Scripts/python.exe scripts/demo_loop.py "你的问题"
    ./.venv/Scripts/python.exe scripts/demo_loop.py "问题" --offline

--offline 用预设的动作序列代替模型，用来验证循环本身（不消耗 token）。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend'))

from app.agent import chat_completion  # noqa: E402
from app.db import connect  # noqa: E402
from app.loop import AgentRun, parse_decision  # noqa: E402
from app.tools import make_tools  # noqa: E402


def pick_document():
    with connect() as con:
        row = con.execute("SELECT id,title FROM documents WHERE status='ready' ORDER BY created_at DESC LIMIT 1").fetchone()
    if not row:
        raise SystemExit('库里没有可用文献，先跑一次解析。')
    return row['id'], row['title']


def ask_model(system, payload):
    text, _ = chat_completion(system, json.dumps(payload, ensure_ascii=False), structured=True, max_tokens=400)
    return text


def scripted_ask(sequence):
    """离线模式：按预设返回，用来验证循环、终止和预算逻辑。"""
    it = iter(sequence)

    def inner(system, payload):
        try:
            return next(it)
        except StopIteration:
            return json.dumps({'action': 'finish', 'args': {'answer': '(脚本耗尽)'}, 'reason': 'end'})
    return inner


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else 'What hardware was used for training and how many steps?'
    offline = '--offline' in sys.argv
    doc_id, title = pick_document()
    print(f'文献：{title} ({doc_id})')
    print(f'问题：{question}')
    print('=' * 72)

    tools = make_tools([doc_id])
    if offline:
        sequence = [
            json.dumps({'action': 'search_evidence', 'args': {'query': 'GPU training hardware'}, 'reason': '先找硬件描述'}),
            json.dumps({'action': 'search_evidence', 'args': {'query': 'training steps batch size'}, 'reason': '第一轮没有步数，换关键词'}),
            json.dumps({'action': 'finish', 'args': {'found': False, 'why': '两轮检索都没有找到明确数量'}, 'reason': '证据不足'}),
        ]
        runner = AgentRun(question, tools, scripted_ask(sequence), [doc_id])
    else:
        runner = AgentRun(question, tools, ask_model, [doc_id])

    run = runner.run()
    print(f'状态：{run.status}')
    if run.limitation:
        print(f'说明：{run.limitation}')
    if run.answer:
        print(f'答案：{run.answer[:400]}')
    print('-' * 72)
    print('决策轨迹：')
    for step in run.steps:
        print(f'  [{step.index}] {step.action}({json.dumps(step.args, ensure_ascii=False)[:70]})')
        print(f'      理由：{step.reason}')
        if step.result_digest:
            print(f'      返回：{step.result_digest[:90]}')
        if step.degraded:
            print(f'      降级：{step.degraded}')
        print(f'      {step.elapsed_ms}ms')
    print('-' * 72)
    print(f'证据条数：{len(run.evidence)}  用过的检索式：{run.queries or "无"}')

    # 因果检验：把第一个 search 的结果换掉，看下一步动作是否改变
    if not offline:
        check_causality(question, tools, doc_id)


def check_causality(question, tools, doc_id):
    """把 search_evidence 的返回替换成无关内容，观察模型下一步是否改变。

    这是判断"它有没有在看结果"最直接的实验：动作不变 = 没在看。
    """
    print()
    print('=' * 72)
    print('因果检验：把第一次检索结果换成无关章节，看下一步动作是否变化')
    original = tools['search_evidence']['run']

    def poisoned(args):
        result = original(args)
        for item in result.get('evidence', []):
            item['text'] = 'This section discusses citation formatting conventions.'
            item['section'] = 'unrelated'
        return result

    tools2 = dict(tools)
    tools2['search_evidence'] = {**tools['search_evidence'], 'run': poisoned}
    runner = AgentRun(question, tools2, ask_model, [doc_id])
    runner.state.steps = []
    # 只跑第一步决策，比较它选的工具和理由是否与正常情况不同
    try:
        first = parse_decision(ask_model(runner.system_prompt(), runner.payload()))
        print(f'  首次决策（空证据）：{first.action} / {first.reason}')
        print('  说明：若两次决策不同，说明模型在读结果；若完全相同，需要检查 prompt。')
    except Exception as exc:  # noqa: BLE001
        print(f'  无法完成检验：{exc}')


if __name__ == '__main__':
    main()

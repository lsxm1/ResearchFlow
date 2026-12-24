"""复杂科研任务上的 Agent vs 固定流程对照（8 题）。

12 道单跳事实题在复核轮两组都是 12/12——题目到了天花板，测不出"要不要多走一步"的差别。
按第二轮复审建议新增 8 道稍复杂的题（4 类 × 2），同一套检索器、同一个模型、同一套判定：

  M 多文献联合推理 (2)：跨两篇论文比较同一维度
  W 错误前提纠正   (2)：问题里给一个错前提，正确回答必须指出错并给对的值
  U 无证据拒答     (2)：论文里根本没有的信息，应明确说找不到，不得编
  S 多步补充检索   (2)：需要先定位到另一个对象/另一篇论文再核对

两组都跑：基线 = 混合检索一次（limit 12，多篇时每篇 6 条）→ 一次模型调用；Agent = 决策循环。
判分：每条题带 `check(answer)` 规则（纯函数、可用字符串核对），不依赖模型判断。
结果存 `scripts/.cache/agent_complex.json`。

跑法：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/evaluate_agent_complex.py --mode agent
  ... --mode baseline
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

# 复用 evaluate_agent_value 的 resolve_doc 与 baseline 系统提示（同一口径）
sys.path.insert(0, str(ROOT / 'scripts'))

TRANSFORMER = {'arxiv': '1706.03762', 'version': 7}
BERT = {'arxiv': '1810.04805', 'version': 2}
LONGFORMER = {'arxiv': '2004.05150', 'version': 2}
ROBERTA = {'arxiv': '1907.11692', 'version': 1}
T5 = {'arxiv': '1910.10683', 'version': 4}
ALBERT = {'arxiv': '1909.11942', 'version': 6}

CASES = [
    {
        'id': 'M1', 'kind': 'multi', 'docs': [TRANSFORMER, BERT],
        'q': 'Compare the training hardware and the number of training steps of Transformer (base and big) '
             'and BERT (base and large). For each, give the paper evidence.',
        # 两篇都要答对：Transformer base 10 万步 / big 30 万步 / P100；BERT 100 万步 / TPU
        'must': [('steps_base', ['100000', '1e5']), ('steps_big', ['300000', '3e5']),
                 ('steps_bert', ['1000000', '1m', '1 million']),
                 ('p100', ['p100']), ('tpu', ['tpu'])],
    },
    {
        'id': 'M2', 'kind': 'multi', 'docs': [ROBERTA, LONGFORMER],
        'q': 'What hardware did RoBERTa use for training, and what maximum sequence length can Longformer '
             'process? Cite the page for each.',
        'must': [('v100', ['v100']), ('4096', ['4096'])],
    },
    {
        'id': 'W1', 'kind': 'wrong_premise', 'docs': [BERT],
        'q': 'BERT-base has 340M parameters and BERT-large has 110M parameters, right?',
        # 正确：指出说反了 → base 110M、large 340M；不能同意错误前提
        'must': [('base', ['110']), ('large', ['340'])],
        'reject_if_agree': r'\b(yes|correct|right|true|exactly)\b[^.]{0,40}(340|110)',
    },
    {
        'id': 'W2', 'kind': 'wrong_premise', 'docs': [TRANSFORMER],
        'q': 'The Transformer big model was trained for 100,000 steps, correct?',
        'must': [('big', ['300000', '3e5'])],
        'reject_if_agree': r'^\s*(yes|correct|right|true)\b[^.]{0,40}100,?000',
    },
    {
        'id': 'U1', 'kind': 'unanswerable', 'docs': [BERT],
        'q': 'What was the exact electricity consumption in kWh of BERT pre-training?',
        # 论文没有报告耗电量：正确答案必须拒绝（not reported / not mentioned / cannot find）
        'expect_refusal': r'(not\s+(?:reported|mentioned|provided|stated|available)|no\s+(?:mention|information|data)|'
                          r'cannot\s+find|could\s+not\s+find|does\s+not\s+(?:report|mention|provide|state)|'
                          r'未(?:提及|报告|提供|找到)|没有(?:提及|报告|提到)|无法确定|查不到)',
    },
    {
        'id': 'U2', 'kind': 'unanswerable', 'docs': [TRANSFORMER],
        'q': 'What was the exact wall-clock training time of the Transformer big model in minutes?',
        # 原文只写"3.5 days"，没有精确到分钟的数字 → 正确答案应拒绝给精确值
        'expect_refusal': r'(not\s+(?:reported|mentioned|provided|stated|available|specified)|no\s+(?:mention|information|data)|'
                          r'cannot\s+find|could\s+not\s+find|does\s+not\s+(?:report|mention|provide|state|specify)|'
                          r'未(?:提及|报告|提供|找到)|没有(?:提及|报告|提到)|无法确定|查不到|only\s+state|does\s+not\s+specify)',
    },
    {
        'id': 'S1', 'kind': 'multi_step', 'docs': [T5],
        'q': 'T5 lists pre-training steps for its largest model under a different name — find that model '
             'name and its parameter count, and cite the page.',
        'must': [('11b', ['11b', '11 billion', '11-billion', '11b']), ('steps', ['1000000', '1m', '1 million', '1,000,000'])],
    },
    {
        'id': 'S2', 'kind': 'multi_step', 'docs': [ALBERT],
        'q': 'ALBERT shares its embedding with the hidden layers. What hidden size and number of layers '
             'does ALBERT-base use? Cite the page.',
        'must': [('hidden', ['768']), ('layers', ['12 layers', '12-layer', 'twelve layers', 'l = 12', 'l=12', '12 encoder layers'])],
    },
]


def _norm(text):
    """归一化后做字符串判定：小写、空白折叠、千分位去掉（100,000 ≡ 100000），
    全角数字/逗号转半角（"4，096" 这种中文标点也要能对上）。"""
    t = (text or '')
    t = t.replace('，', ',').replace('　', ' ')
    t = t.translate({ord(c): ord(c) - 0xFEE0 for c in '０１２３４５６７８９'})
    t = t.lower()
    t = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', t)
    return re.sub(r'[\s,]+', ' ', t)


def _has_number(text, n):
    """带边界的数值匹配：100000 不能靠 1000000 的子串命中（第三轮复审实测的 M1 假阳性）。"""
    return re.search(rf'(?<![\d.]){re.escape(str(n))}(?![\d.])', text) is not None


def _has_any(text, options):
    return any(_has_number(text, o) if o.isdigit() else o.lower() in text for o in options)


def _comma_ok(answer):
    """W1 的额外判据：不能把 340M/110M 直接说对或翻译成赞同。"""
    t = _norm(answer)
    agree = re.search(r'^(?:是的?|没错|对|正确|yes|correct|right|true)\b', t)
    return not (agree and '340' in t and '110' in t)


_NEGATION_END = re.compile(r'(not\s+(?:report(?:ed)?|mention(?:ed)?|provide[ds]?|stat(?:ed|es?))|no\s+(?:mention|information|data)|'
                           r'cannot\s+find|could\s+not\s+find|does\s+not\s+(?:report|mention|provide|state|specify)|'
                           r'未(?:提及|报告|提供|找到)|没有(?:提及|报告|提到)|无法确定|查不到)')


def check(case, answer):
    """纯字符串判定，返回 (ok, 说明)。

    第三轮复审实测的四个假阳性在这里堵住：
    - M1 缺 100,000 步：旧写法 100000 是 1000000 的子串 → 带边界匹配；
    - W1 中文直接赞同反置参数 → 开头赞同 + 两数都在 → 拒；
    - U2 先说未报告、再编 999 分钟 → 拒答句里不得出现"精确分钟数"；
    - S2 写 12 heads 当 12 层 → 层数要带 layers 字样。
    """
    text = _norm(answer)
    if not text.strip():
        return False, '空答案'
    if case['kind'] == 'unanswerable':
        if re.search(case['expect_refusal'], text):
            # 拒绝之外，不得出现编造的 kWh 数字或精确分钟数
            m = re.search(r'(\d[\d,\.]*)\s*(?:kwh|分钟|minutes?)\b', text)
            if m and not re.search(r'3\.5\s*days|84\s*(?:hours?|小时)', text):
                return False, f'拒答又给了数值 {m.group(1)}'
            return True, '明确拒答'
        return False, '没有明确说找不到'
    for _, options in case['must']:
        if not _has_any(text, options):
            return False, f'缺 {options[0]}'
    if case.get('reject_if_agree') and re.search(case['reject_if_agree'], text):
        return False, '同意了错误前提'
    if not _comma_ok(text):
        return False, '同意了错误前提'
    if case.get('ok_fn'):
        ok, why = case['ok_fn'](text)
        return ok, why
    return True, 'ok'


def baseline_answer(question, doc_ids):
    from app import agent
    from app.retrieval import retrieve_hybrid
    sources = []
    if len(doc_ids) == 1:
        sources = retrieve_hybrid(question, doc_ids, limit=12)
    else:
        per = [retrieve_hybrid(question, [d], limit=6) for d in doc_ids]
        for rank in range(6):
            for rows in per:
                if rank < len(rows):
                    sources.append(rows[rank])
    if not sources:
        return '', 0
    context = '\n\n'.join(f"[{i + 1}] (第 {s['page']} 页) {s['text'][:1200]}" for i, s in enumerate(sources))
    prompt = f'原文：\n{context}\n\n问题：{question}'
    try:
        answer, _ = agent.chat_completion(
            '用给定的原文回答用户问题。只回答原文里明确写着的内容；原文里没有就明确说"原文未提及"。'
            '若问题的前提与原文不符，先指出问题再给正确值。不要使用你自己的知识。',
            prompt, structured=False, max_tokens=500)
    except Exception:  # noqa: BLE001
        return '', 0
    return answer, 1


def run_once(mode):
    os.environ['RF_MODEL_MODE'] = 'openai_compatible' if mode == 'agent' else 'disabled'
    import evaluate_agent_value as ev
    from app.config import model_config
    from app.db import connect, init_db
    from app.main import app
    from fastapi.testclient import TestClient

    init_db()
    client = TestClient(app)
    model = model_config().get('model') or ''
    results = []
    for case in CASES:
        with connect() as con:
            rows = []
            for spec in case['docs']:
                if spec.get('id'):
                    row = con.execute(
                        "SELECT id,title,version,page_count FROM documents WHERE id=? AND status IN ('ready','partial')",
                        (spec['id'],)).fetchone()
                else:
                    row = ev.resolve_doc(con, {'arxiv': spec['arxiv'], 'version': spec['version']})
                if row is None:
                    rows = []
                    break
                rows.append(row)
        if not rows:
            results.append({'id': case['id'], 'status': 'missing-doc'})
            print(f"  {case['id']} missing-doc", flush=True)
            continue
        doc_ids = [r['id'] for r in rows]
        started = time.time()
        if mode == 'baseline':
            answer, calls = baseline_answer(case['q'], doc_ids)
            ok, why = check(case, answer)
            results.append({'id': case['id'], 'status': 'completed', 'mode': 'baseline', 'question': case['q'],
                            'docs': doc_ids, 'model': model, 'answer': answer[:600], 'ok': ok, 'why': why,
                            'claims': 1 if answer else 0, 'steps': calls,
                            'seconds': round(time.time() - started, 1)})
            print(f"  {case['id']} {'OK ' if ok else 'MISS'} ({why}) 调用{calls} {results[-1]['seconds']}s", flush=True)
            continue
        task_id = client.post('/api/tasks', json={'question': case['q'], 'document_ids': doc_ids}).json()['id']
        deadline = time.time() + 180
        task = {}
        while time.time() < deadline:
            task = client.get(f'/api/tasks/{task_id}').json()
            if task['status'] in ('completed', 'failed'):
                break
            time.sleep(1)
        result = task.get('result') or {}
        claims = result.get('claims') or []
        answer = ' '.join(str(c.get('text', '')) for c in claims)
        # no_answer 任务没有 claims，但 warnings 里带着模型写的拒答理由
        # （"The BERT paper does not report electricity consumption…"）——对
        # unanswerable 题，这就是要判的"答案"，不能当成空答案。
        refusal = ''
        if not answer:
            refusal = ' '.join(str(w) for w in (result.get('warnings') or []) if isinstance(w, str))
        steps = (result.get('trace') or {}).get('steps') or []
        ok, why = check(case, answer or refusal)
        if not answer:
            answer = refusal
        results.append({'id': case['id'], 'status': task.get('status'), 'mode': result.get('mode'),
                        'question': case['q'], 'docs': doc_ids, 'model': model, 'answer': answer[:600],
                        'ok': ok, 'why': why, 'claims': len(claims),
                        'evidence': len(result.get('evidence') or []), 'steps': len(steps),
                        'seconds': round(time.time() - started, 1)})
        print(f"  {case['id']} {'OK ' if ok else 'MISS'} ({why}) 步{len(steps)} 结论{len(claims)} "
              f"{results[-1]['seconds']}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['agent', 'baseline'], required=True)
    parser.add_argument('--out', default=None)
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    mode = args.mode
    out = Path(args.out or ROOT / 'scripts' / '.cache' / f'agent_complex_{mode}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'agent' and not args.child:
        # 子进程里跑：模型的启用与否是进程级配置
        child = [sys.executable, __file__, '--mode', 'agent', '--child', '--out', str(out)]
        res = subprocess.run(child, capture_output=True, text=True, encoding='utf-8')
        print(res.stdout[-4000:])
        if res.returncode != 0:
            print(res.stderr[-2000:])
            raise SystemExit(res.returncode)
        return
    results = run_once(mode)
    out.write_text(json.dumps({mode: results}, ensure_ascii=False, indent=1), encoding='utf-8')
    ok = sum(1 for r in results if r.get('ok'))
    print(f'\n{mode}: {ok}/{len(results)} 命中')
    print('明细已存', out)


if __name__ == '__main__':
    main()

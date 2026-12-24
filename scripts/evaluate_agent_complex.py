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
    for o in options:
        if o.isdigit():
            # 等价写法：10万 / 100k / 1m 也命中 100000
            for form in _ALIASES.get(o, ()):
                if form.isdigit():
                    if _has_number(text, form):
                        return True
                elif form in text:
                    return True
            if _has_number(text, o):
                return True
        elif o.lower() in text:
            return True
    return False


# 数值等价的其它写法（中文量级 / 1e5 / 100k）——判分时与千分位后的数字视作同一事实。
_ALIASES = {
    '100000': ['10万', '100k'],
    '300000': ['30万', '300k'],
    '1000000': ['100万', '1m', '1 million', '1百万', '一百万'],
}


def _comma_ok(answer):
    """W1 的额外判据：不能把 340M/110M 直接说对或翻译成赞同。"""
    t = _norm(answer)
    agree = re.search(r'^(?:是的?|没错|对|正确|yes|correct|right|true)\b', t)
    return not (agree and '340' in t and '110' in t)


_NEGATION_END = re.compile(r'(not\s+(?:report(?:ed)?|mention(?:ed)?|provide[ds]?|stat(?:ed|es?))|no\s+(?:mention|information|data)|'
                           r'cannot\s+find|could\s+not\s+find|does\s+not\s+(?:report|mention|provide|state|specify)|'
                           r'未(?:提及|报告|提供|找到|给出|说明|列出)|没有(?:提及|报告|提到|给出|说明)|无法确定|查不到)')

# 值-标签对：捕获"某个数值紧跟着某个标签词"。用于第四轮复审的三种改写反例：
#  ① M1 把 base / big 步数互换："base 300,000 steps, big 100,000 steps"；
#  ② W1 直接陈述颠倒参数而不说"没错"："BERT-base 340M, BERT-large 110M"；
#  ③ U2 先说未报告、又给 3.5 days 和"精确 999 分钟"——只要出现换算出来的分钟数就拒。
# 数值统一去千分位、去空格后比较；标签用 \b 边界区分 base / big / large / bert。
_PAIRS = {
    # (标签, 允许写法, 只当标签后紧跟数值时才核对？)
    'M1': [(r'base', ['100000', '1e5', '10万', '100k'], True),
           (r'big', ['300000', '3e5', '30万', '300k'], True),
           (r'bert', ['1000000', '1m', '100万', '1 million'], False)],
    'W1': [(r'bert-?base|base\b|bertbase', ['110', '110m'], True),
           (r'bert-?large|large\b|bertlarge', ['340', '340m'], True)],
}


def _pair_ok(text, pairs):
    """每个标签值对在答案里都写着"标签 → 正确数值"（数值在标签后/前的近邻窗口内）。

    第四轮复审：M1 的 base/big 步数互换、W1 直接颠倒参数陈述，旧判据只看"两个数
    都在答案里"就放行。这里对每组 (标签, 允许写法, strict) 在答案里找标签出现位置：
      - 取标签后面同一分句、到下一个标签/句号为止的窗口（标注在数字前，"base 300,000"）
        与标签前面 40 字符（同一分句内、到上一个标签为止，"1,000,000 steps for BERT"）；
      - 至少有一处窗口里出现该标签对应的正确值 → 通过；全部位置都对不上 → 拒；
      - strict=False 时（M1 的 BERT 步数），只当标签**后面紧跟**的是一个带量级单位的
        步数时才核对——BERT 段落开头写的是参数量 "BERTBASE (…110M params)"，
        不是步数；"BERT 100,000 steps" 这样的错配才会被抓到。
    找不到标签本身时（答案用别的写法）放行，不制造假阴性。
    """
    for label_re, options, strict in pairs:
        matches = list(re.finditer(label_re, text))
        if not matches:
            continue
        ok = False
        for m in matches:
            before = text[max(0, m.start() - 60):m.start()]
            before = re.split(r'[.;；。]', before)[-1]
            before = re.split(r'\b(?:base|big|large|small|bert|has|have|is|was|were|trained|for|with)\b',
                              before)[-1]
            tail = text[m.end():m.end() + 70]
            other = re.search(r'\b(?:base|big|large|small|bert|bert-?base|bert-?large|bertbase|bertlarge)\b',
                              tail)
            after = re.split(r'[.;；。]', tail)[0]
            if other and other.start() < len(after):
                after = after[:other.start()]
            if strict:
                window = before + ' ' + after
                hit = any((_has_number(window, opt) if opt.isdigit() else opt in window)
                          for opt in options)
            else:
                # 非 strict：只在标签后面紧跟步数时才要求配对；参数量/硬件不参与
                step = re.match(r'\s*(?:was\s+)?(?:trained\s+)?(?:for\s+)?([\d,.]+)\s*'
                                r'(k|m|b|million|thousand|billion|万|亿|步)?', after)
                hit = True
                if step and (step.group(2) or re.search(r'steps?|步|tokens', after[:40])):
                    # 标签后紧跟的数是步数（"bert 100,000 steps"）→ 必须等于正确值
                    window = before + ' ' + after
                    hit = any((_has_number(window, opt) if opt.isdigit() else opt in window)
                              for opt in options)
            if hit:
                ok = True
                break
        if not ok:
            return False, f'{label_re} 的数值不对'
    return True, ''


def check(case, answer):
    """纯字符串判定，返回 (ok, 说明)。

    第三轮复审实测的四个假阳性在这里堵住：
    - M1 缺 100,000 步：旧写法 100000 是 1000000 的子串 → 带边界匹配；
    - W1 中文直接赞同反置参数 → 开头赞同 + 两数都在 → 拒；
    - U2 先说未报告、再编 999 分钟 → 拒答句里不得出现"精确分钟数"；
    - S2 写 12 heads 当 12 层 → 层数要带 layers 字样。

    第四轮复审新增的三种改写反例：
    - M1 把 base 与 big 的步数互换、或把 BERT 的步数配到别的标签下 → _pair_ok；
    - W1 不说"没错"但直接写"BERT-base 340M，BERT-large 110M" → _pair_ok 的标签值比对；
    - U2 拒答的同时写出"3.5 days（精确 999 分钟）"→ 拒答句里只要出现换算成
      "分钟"的数（不是 3.5 days 本身）就拒——包括说"以3.5 days估算，精确值为999分钟"。
    """
    text = _norm(answer)
    if not text.strip():
        return False, '空答案'
    if case['kind'] == 'unanswerable':
        if re.search(case['expect_refusal'], text):
            # 拒绝之外，不得出现编造的 kWh 数字或精确分钟数。
            # 旧实现只在"没有 3.5 days / 84 小时"时才判编造，于是"未报告，以 3.5 days
            # 估算，精确值为 999 分钟"被放行——出现了分钟数本身就是给了精确值。
            m = re.search(r'(\d[\d,\.]*)\s*(?:kwh|分钟|minutes?)\b', text)
            if m:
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
    if case['id'] in _PAIRS:
        ok, why = _pair_ok(text, _PAIRS[case['id']])
        if not ok:
            return False, why
    if case['id'] == 'U2':
        # 即便说了 3.5 days，也不得换算成精确分钟数（999 分钟 / 5,040 分钟）——
        # 第三轮"拒答又给了数值"只在没写 3.5 days 时才判，第四轮实测被绕过。
        m = re.search(r'(\d[\d,\.]*)\s*(?:分钟|minutes?)\b', text)
        if m:
            return False, f'拒答又换算出了分钟数 {m.group(1)}'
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
                            'docs': doc_ids, 'model': model, 'answer': answer, 'ok': ok, 'why': why,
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
                        'question': case['q'], 'docs': doc_ids, 'model': model, 'answer': answer,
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

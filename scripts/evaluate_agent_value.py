"""Agent 到底带来了什么：同一套题，跑「模型决策」与「固定流程」两遍。

为什么做这个：整个项目的抗幻觉、检索、解析都是工程能力，只有"agent"这一项
一直在靠叙述支撑——说"模型自己选下一步"，但没证明过这比固定流程强。

对照组不是我捏的：`collect_evidence()` 是模型未配置时用户真实看到的降级路径
（`mode=evidence_only`），评审打开没配 key 的演示看到的就是它。所以这不是
"故意做一个很差的基线"，而是产品里真实存在的第二条路。

判据只用能从原文核对的题：型号看得见、数字查得到。宁可 12 道题，不凑到 55 道
掺主观题——样本小可以说明，题目不干净则整个结论作废。

跑法：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/evaluate_agent_value.py
  ... --mode agent       只跑 agent 组
  ... --mode baseline    只跑固定流程组
  ... --compare          跑两组并出对比表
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

# 每题：问法、目标论文（按 arXiv 编号 + 版本绑定，不信模糊标题）、必须出现的关键事实、可选的反例。
# 「必须出现」只放原文里明确写着的型号或数字，不放推断性结论。
#
# 早期按 `title LIKE '%BERT%' ORDER BY page_count DESC` 选文：结果 18 页的 ALBERT
# 排到了 16 页的 BERT 前面（即使改回真 ALBERT 17 页也照样错），B3 实际问的是
# ALBERT，答案里出现 T-ED 也被判为命中。所以现在绑死 `arxiv` + `version`，
# `paper` 只保留为标签。
CASES = [
    {'id': 'A1', 'paper': 'Attention Is All You Need', 'arxiv': '1706.03762', 'version': 7,
     'q': 'What hardware was used to train the models?',
     'must': ['p100'], 'kind': 'word'},
    {'id': 'A2', 'paper': 'Attention Is All You Need', 'arxiv': '1706.03762', 'version': 7,
     'q': 'How many training steps did the base model take?',
     'must': ['100000'], 'kind': 'number'},
    {'id': 'A3', 'paper': 'Attention Is All You Need', 'arxiv': '1706.03762', 'version': 7,
     'q': 'How many parameters does the base model have?',
     'must': ['65'], 'kind': 'million'},
    {'id': 'A4', 'paper': 'Attention Is All You Need', 'arxiv': '1706.03762', 'version': 7,
     'q': 'How many parameters does the big model have?',
     'must': ['213'], 'kind': 'million'},
    {'id': 'A5', 'paper': 'Attention Is All You Need', 'arxiv': '1706.03762', 'version': 7,
     'q': 'How many layers does the encoder have in the base model?',
     'must': ['6'], 'kind': 'count'},
    {'id': 'B1', 'paper': 'BERT', 'arxiv': '1810.04805', 'version': 2,
     'q': 'How many parameters does BERT-base have?',
     'must': ['110'], 'kind': 'million'},
    {'id': 'B2', 'paper': 'BERT', 'arxiv': '1810.04805', 'version': 2,
     'q': 'How many parameters does BERT-large have?',
     'must': ['340'], 'kind': 'million'},
    {'id': 'B3', 'paper': 'BERT', 'arxiv': '1810.04805', 'version': 2,
     'q': 'How many pre-training steps were used?',
     'must': ['1000000'], 'kind': 'number',
     # B3 问的是 BERT 的预训练步数。历史上被计为命中的答案是
     # "The Transformer encoder-decoder (T-ED) was trained for 1 million steps."——
     # 数字碰巧相同，主体错了。答案点名别的模型即不算命中。
     'reject': ['t-ed', 'encoder-decoder', 'encoder–decoder', 'encoder decoder']},
    {'id': 'B4', 'paper': 'BERT', 'arxiv': '1810.04805', 'version': 2,
     'q': 'What hardware was used for pre-training?',
     'must': ['tpu'], 'kind': 'word'},
    # L1 原题面 "maximum sequence length used in the experiments" 有歧义：Longformer 里
    # 4,096 是模型支持的上限、预训练最后阶段是 23,040、评测用的是 32,256，三个数字都在
    # 论文里。复测时模型与基线都答出 23,040/32,256 却被原 ground truth 判错。
    # 改成明确问模型能处理的最大序列长度（原文 p6 "can process sequences up to 4,096 tokens long"）。
    {'id': 'L1', 'paper': 'Longformer', 'arxiv': '2004.05150', 'version': 2,
     'q': 'What is the maximum sequence length that the Longformer model can process?',
     'must': ['4096'], 'kind': 'number'},
    {'id': 'R1', 'paper': 'RoBERTa', 'arxiv': '1907.11692', 'version': 1,
     'q': 'What hardware was used for training?',
     'must': ['v100'], 'kind': 'word'},
    {'id': 'T1', 'paper': 'T5', 'arxiv': '1910.10683', 'version': 4,
     'q': 'How many parameters does the largest model have?',
     'must': ['11'], 'kind': 'billion'},
]

# 否定词（出现在命中词前面若干个词以内，该次出现就不算数）
NEGATION = re.compile(
    r"\b(?:no|not|never|without|none|neither|nor|cannot|can't|isn't|wasn't|weren't|"
    r"doesn't|didn't|don't|hasn't|haven't|hadn't)\b")
NEGATED_AFTER = re.compile(r"^\s*(?:(?:was|were|is|are|has|have|had|did|do|does)\s+)?not\b", re.I)
# 单位后面不能紧跟字母（"65 models" 的 m 不是 million）；用负前瞻卡住，单位不成立时
# 正则回退到不带单位的分支，数字 65 仍然被保留。
NUMBER_UNIT = re.compile(r'(\d+(?:\.\d+)?)\s*(?:(billion|million|thousand|k|m|b)(?![a-z]))?', re.I)
SCALE = {'billion': 1e9, 'b': 1e9, 'million': 1e6, 'm': 1e6, 'thousand': 1e3, 'k': 1e3}


def normalise_numbers(text):
    """把 65M / 65 million / 65,000,000 归一成数值集合。

    两个已修复的坑：
    1. 旧版对每个数**同时**加入带单位和不带单位两个值。于是 "65 billion"
       既产出 65e9 也产出 65，A3（预期 65 million）被 65 命中——量级错了却算对。
       现在带了单位就只保留换算后的值；裸数字（如 "6 layers"）才保留原值。
    2. 单位后面不能再跟字母："65 models" 的 m 不是百万。
    """
    out = set()
    lowered = (text or '').lower().replace(',', '')
    for match in NUMBER_UNIT.finditer(lowered):
        unit = (match.group(2) or '').lower()
        out.add(float(match.group(1)) * SCALE.get(unit, 1))
    return out


def _affirmed(text, token):
    """token 至少有一次**不是被否定**的出现。

    "No TPU was used." 含 'tpu' 曾被当成"用了 TPU"（B4 因此历史判命中）。
    只认前面 6 个词内没有否定词、且后面不是 "was not / is not" 的出现。
    """
    lowered = (text or '').lower()
    for match in re.finditer(r'\b' + re.escape(token) + r'\b', lowered):
        before = lowered[max(0, match.start() - 48):match.start()]
        after = lowered[match.end():match.end() + 24]
        if NEGATION.search(before) or NEGATED_AFTER.match(after):
            continue
        return True
    return False


def hit(case, answer):
    text = (answer or '').lower()
    for bad in case.get('reject', ()):
        if bad in text:
            return False
    if case['kind'] == 'word':
        return any(_affirmed(text, token) for token in case['must'])
    expected = float(case['must'][0])
    kind = case['kind']
    scale = {'million': 1e6, 'billion': 1e9}.get(kind, 1)
    numbers = normalise_numbers(answer)
    return any(abs(value - expected * scale) < 1e-6 for value in numbers)


def resolve_doc(con, case):
    """按 arXiv 编号 + 版本定位文档；绑不定就返回 None，不拿别的论文凑数。"""
    rows = con.execute(
        "SELECT id, title, version, page_count FROM documents WHERE arxiv_id=? AND archived=0 "
        "AND status IN ('ready','partial')", (case.get('arxiv'),)).fetchall()
    wanted = case.get('version')
    for row in rows:
        if wanted is not None and row['version'] == wanted:
            return row
    return rows[0] if rows else None


BASELINE_SYSTEM = (
    '用给定的原文回答用户问题。只回答原文里明确写着的内容；'
    '原文里没有就回答"原文未提及"。不要使用你自己的知识。'
)


def baseline_answer(question, doc_id):
    """固定流程基线：检索一次 → 一次模型调用 → 出答案。

    这是对照的正确形态。第一版我拿 `evidence_only` 当基线，结果是 0/12 命中、
    0 条结论——它根本不产出答案，比出来的只是"有模型 vs 没模型"，没有信息量。
    真正该问的是：**在用同一个模型、同一批原文的前提下，"让模型自己选下一步"
    比"代码固定检索一次再回答"强多少。**

    检索器必须和 Agent 用同一个（retrieve_hybrid）：给基线旧版纯 BM25、给 Agent
    混合检索，差值里就混进了检索器的贡献，归不到"规划"头上。
    """
    from app import agent
    from app.retrieval import retrieve_hybrid

    sources = retrieve_hybrid(question, [doc_id], limit=12)
    if not sources:
        return '', 0
    context = '\n\n'.join(f"[{index + 1}] (第 {item['page']} 页) {item['text'][:1200]}"
                          for index, item in enumerate(sources))
    prompt = f'原文：\n{context}\n\n问题：{question}'
    try:
        answer, _ = agent.chat_completion(BASELINE_SYSTEM, prompt, structured=False, max_tokens=400)
    except Exception:  # noqa: BLE001 - 单题失败记为未命中，不中断整轮
        return '', 0
    return answer, 1


def run_once(mode):
    """在子进程里跑：模型的启用与否是进程级配置，同进程内切换会污染已建好的 client。"""
    os.environ['RF_MODEL_MODE'] = 'openai_compatible' if mode == 'agent' else 'disabled'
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
            row = resolve_doc(con, case)
        if row is None:
            results.append({'id': case['id'], 'status': 'missing-doc'})
            print(f"  {case['id']} missing-doc ({case.get('arxiv')})", flush=True)
            continue
        started = time.time()
        if mode == 'baseline':
            answer, calls = baseline_answer(case['q'], row['id'])
            results.append({'id': case['id'], 'status': 'completed', 'mode': 'baseline',
                            'question': case['q'], 'doc': row['id'], 'doc_title': row['title'],
                            'doc_version': row['version'], 'model': model,
                            'answer': answer[:400], 'ok': hit(case, answer),
                            'claims': 1 if answer else 0, 'evidence': 0,
                            'steps': calls, 'seconds': round(time.time() - started, 1)})
            print(f"  {case['id']} {'OK ' if results[-1]['ok'] else 'MISS'} "
                  f"调用{calls} {results[-1]['seconds']}s", flush=True)
            continue
        task_id = client.post('/api/tasks', json={'question': case['q'],
                                                 'document_ids': [row['id']]}).json()['id']
        deadline = time.time() + 150
        task = {}
        while time.time() < deadline:
            task = client.get(f'/api/tasks/{task_id}').json()
            if task['status'] in ('completed', 'failed'):
                break
            time.sleep(1)
        result = task.get('result') or {}
        claims = result.get('claims') or []
        answer = ' '.join(str(item.get('text', '')) for item in claims)
        steps = (result.get('trace') or {}).get('steps') or []
        pages = sorted({(item.get('page')) for item in (result.get('evidence') or []) if item.get('page')})
        results.append({
            'id': case['id'], 'status': task.get('status'), 'mode': result.get('mode'),
            'question': case['q'], 'doc': row['id'], 'doc_title': row['title'],
            'doc_version': row['version'], 'model': model,
            'answer': answer[:400], 'ok': hit(case, answer),
            'claims': len(claims), 'evidence': len(result.get('evidence') or []),
            'evidence_pages': pages,
            'steps': len(steps), 'seconds': round(time.time() - started, 1),
        })
        print(f"  {case['id']} {'OK ' if results[-1]['ok'] else 'MISS'} "
              f"步{len(steps)} 结论{len(claims)} {results[-1]['seconds']}s", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description='Agent vs 固定流程对照')
    parser.add_argument('--mode', choices=['agent', 'baseline'], help='只跑一组')
    parser.add_argument('--compare', action='store_true', help='跑两组并输出对比')
    parser.add_argument('--out', default='scripts/.cache/agent_value.json')
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.mode:
        rows = run_once(args.mode)
        payload = json.loads(out.read_text(encoding='utf-8')) if out.is_file() else {}
        payload[args.mode] = rows
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
        passed = sum(1 for row in rows if row.get('ok'))
        print(f'\n{args.mode}: {passed}/{len(rows)} 命中')
        return 0

    if args.compare:
        # 必须开子进程：`app.config` 在首次 import 时就把 model_mode 固化了，
        # 同一进程里改环境变量再跑第二遍，读到的还是第一遍的配置。
        for mode in ('baseline', 'agent'):
            print(f'\n=== {mode} ===', flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            '--mode', mode, '--out', args.out], check=False)
        payload = json.loads(out.read_text(encoding='utf-8'))
        for mode in ('baseline', 'agent'):
            rows = payload[mode]
            ok = sum(1 for r in rows if r.get('ok'))
            steps = sum(r.get('steps') or 0 for r in rows)
            print(f'{mode:<10} 命中 {ok}/{len(rows)}  总步数 {steps}')
        print(f'\n明细已存 {out}')
        return 0

    parser.print_help()
    return 1


if __name__ == '__main__':
    sys.exit(main())

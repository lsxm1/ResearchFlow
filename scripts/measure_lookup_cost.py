"""定位成本的实测：不用系统时，要翻多少页才能确认一个事实；用系统时又是多少。

为什么做这个：官方 f 组写「是否有助于显著提升科研人员的阅读与写作效率」。
我们没有真人用户实验——这条短板写在文档里不遮。这里能量的是**可复核的那一半**：
同一批 12 道事实题，在没有系统的情况下（打开 PDF、用查找框搜关键词），
为确认一个数字/型号要逐页检查多少页；而系统给出的答案自带页码锚点，直达 1 页。

同时把系统侧耗时也列出来（来自 scripts/.cache/agent_value.json 的实跑记录）：
命中率之外的另一面是**代价**——每题 3–7 秒、2–5 步，不等于"免费"。

口径（先写清楚，避免把"翻页数"说成"省了多少分钟"）：
- 不用系统 = 在目标论文的 PDF 文本层里做关键词查找（大小写不敏感、数字允许千分位），
  统计"命中页数"——人要确认答案，必须把这些页逐页打开看一遍。
  同名版本文献（如 Attention 有 3 份）都要查，所以按版本分别统计并合计。
- 用系统 = 系统答案带证据引用（1 条或多条证据，每条都定位到具体页）。
  这里只记"答案命中且引用有效"的题，按 1 个锚点页计。
- 局限：这是**定位成本**，不是"省下多少分钟"；没有真人计时；题目为自选 12 道事实题。

跑法：
  ./.venv/Scripts/python.exe scripts/measure_lookup_cost.py
"""
import json
import os
import re
import sqlite3
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from evaluate_agent_value import CASES  # noqa: E402 - 只取题目定义，main 有 guard

DATA = Path(os.environ.get('RF_DATA_DIR', str(ROOT / 'data_test')))
DB = DATA / 'researchflow.sqlite3'
CACHE = ROOT / 'scripts' / '.cache' / 'agent_value.json'


def token_pattern(token: str, kind: str):
    """把"要在 PDF 里找的那个词"变成查找框里的模式。

    数字按右起三位加可选逗号（100000 → 100,?000），因为 PDF 里两种写法都有；
    词（p100 / tpu / v100）按词边界，避免把 "tpuzzles" 当命中。
    """
    tok = str(token).strip()
    if kind == 'word':
        return re.compile(r'(?<![a-z0-9])' + re.escape(tok.lower()) + r'(?![a-z0-9])', re.I)
    if tok.isdigit() and len(tok) >= 4:
        groups = []
        rest = tok
        while len(rest) > 3:
            groups.append(rest[-3:])
            rest = rest[:-3]
        groups.append(rest)
        groups.reverse()
        return re.compile(r'(?<![\d.,])' + ',?'.join(re.escape(g) for g in groups) + r'(?![\d])')
    return re.compile(r'(?<![\d.])' + re.escape(tok) + r'(?![\d])')


# 题目里的"论文名"不一定是标题开头：T5 那篇的标题是 "Exploring the Limits of Transfer
# Learning with T5"。严格匹配找不到时的兜底别名（按标题子串）只放这一条。
ALIASES = {'T5': 'transfer learning with t5'}


def paper_docs(con, title_hint: str):
    """同一篇论文的全部在库版本。

    不能用 LIKE '%hint%'：'attention' 会捞进 Fastformer、FlashAttention，
    'BERT' 会捞进 ALBERT / RoBERTa / DistilBERT——那些是别的论文，不是"同名多版本"。
    判据是标题等于该名，或以该名加冒号/逗号/括号开头（'BERT: Pre-training of …'）。
    """
    hint = title_hint.strip().lower()
    rows = con.execute(
        "SELECT id, filename, title, version, page_count FROM documents "
        "WHERE archived=0 AND status IN ('ready','partial')").fetchall()
    docs = []
    for row in rows:
        title = (row['title'] or '').strip().lower()
        if (title == hint or title.startswith(hint + ':') or title.startswith(hint + ',')
                or title.startswith(hint + ' (') or title.startswith(hint + ' -')):
            docs.append(dict(row))
    if not docs and title_hint in ALIASES:
        alias = ALIASES[title_hint]
        docs = [dict(row) for row in rows if alias in (row['title'] or '').lower()]
    return docs


def manual_cost(con, case):
    """不用系统：在目标论文（含全部版本）里做关键词查找，人要检查多少页。"""
    docs = paper_docs(con, case['paper'])
    pattern = token_pattern(case['must'][0], case['kind'])
    doc_rows = []
    for doc in docs:
        pages = con.execute('SELECT page, text FROM pages WHERE document_id=? ORDER BY page',
                            (doc['id'],)).fetchall()
        hits = [row['page'] for row in pages if pattern.search(row['text'] or '')]
        occurrences = sum(len(pattern.findall(row['text'] or '')) for row in pages)
        doc_rows.append({'id': doc['id'], 'filename': doc['filename'], 'version': doc['version'],
                         'pages': doc['page_count'], 'hit_pages': len(hits), 'hits': occurrences,
                         'pages_hit': hits})
    return {'docs': doc_rows}


def system_cost(cache, case_id):
    for mode in ('agent',):
        for row in (cache.get(mode) or []):
            if row.get('id') == case_id:
                return {'ok': bool(row.get('ok')), 'seconds': row.get('seconds'),
                        'steps': row.get('steps'), 'evidence': row.get('evidence')}
    return None


def main() -> int:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    cache = json.loads(CACHE.read_text(encoding='utf-8')) if CACHE.is_file() else {}
    rows = []
    print(f'库：{DB}')
    print(f"{'题':<3} {'论文':<24} {'查的词':<8} {'版本':>3} {'总页':>4} {'命中页':>5} {'次数':>5} "
          f"{'系统秒':>6} {'步':>2} {'命中':>4}")
    for case in CASES:
        manual = manual_cost(con, case)
        docs = manual['docs']
        total_pages = sum(d['pages'] for d in docs)
        hit_pages = sum(d['hit_pages'] for d in docs)
        hits = sum(d['hits'] for d in docs)
        system = system_cost(cache, case['id']) or {}
        rows.append({'id': case['id'], 'paper': case['paper'], 'token': case['must'][0],
                     'kind': case['kind'], 'versions': len(docs), 'total_pages': total_pages,
                     'hit_pages': hit_pages, 'hits': hits, 'docs': docs, 'system': system})
        print(f"{case['id']:<3} {case['paper'][:24]:<24} {case['must'][0]:<8} {len(docs):>3} "
              f"{total_pages:>4} {hit_pages:>5} {hits:>5} "
              f"{str(system.get('seconds', '-')):>6} {str(system.get('steps', '-')):>2} "
              f"{'OK' if system.get('ok') else 'MISS':>4}")

    hit_pages = [r['hit_pages'] for r in rows if r['hit_pages']]
    ok_rows = [r['system'] for r in rows if r['system'] and r['system'].get('ok')]
    secs = [float(s['seconds']) for s in ok_rows if s.get('seconds') is not None]
    steps = [int(s['steps']) for s in ok_rows if s.get('steps') is not None]
    print('\n== 汇总 ==')
    print(f'有命中页的题：{len(hit_pages)}/{len(rows)}；'
          f'人需逐页确认的页数 中位 {statistics.median(hit_pages):.0f}，最多 {max(hit_pages)}，'
          f'平均 {statistics.mean(hit_pages):.1f}')
    print(f'系统命中 {len(ok_rows)}/{len(rows)}；命中题耗时 中位 {statistics.median(secs):.1f}s，'
          f'最长 {max(secs):.1f}s；步数 中位 {statistics.median(steps):.0f}')
    out = ROOT / 'scripts' / '.cache' / 'lookup_cost.json'
    out.write_text(json.dumps({'rows': rows, 'db': str(DB)}, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    print(f'明细已存 {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

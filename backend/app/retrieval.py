"""Dependency-light lexical BM25 baseline. Dense retrieval is a later milestone."""
import heapq
import json
import math
import re
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from .db import connect
from .documents import words

ALIASES = {
    '硬件': 'hardware gpu tpu training', '显卡': 'gpu hardware', '训练': 'training',
    '超参数': 'hyperparameters adam beta optimizer', '参数': 'parameters',
    '注意力': 'attention', '模型': 'model', '结构': 'architecture',
    '批次': 'batch', '优化器': 'optimizer adam', '学习率': 'learning rate',
    '翻译': 'translation bleu', '数据集': 'dataset data', '编码器': 'encoder',
    '硬件环境': 'gpu tpu processor accelerator', '设备': 'gpu tpu chips',
    # 关键补充：BERT 论文写的是 TPU，用户问的是 GPU。不做同义扩展就永远搜不到那句话。
    'hardware': 'gpu tpu nvidia processor accelerator chips pod',
    'gpu': 'tpu chips accelerators pod cloud',
    'tpu': 'gpu chips accelerators pod cloud',
    'device': 'gpu tpu chips',
    # 论文用单字母符号描述模型规模（L=12, H=768, A=12），用户问的是英文全称。
    # 不映射就永远对不上——实测问 "how many layers" 时正确答案排在六名之外。
    'layers': 'l transformer blocks depth',
    'layer': 'l transformer blocks',
    'heads': 'a attention heads',
    'head': 'a attention head',
    'hidden': 'h hidden size dimension',
    'dimension': 'h hidden size',
    'parameters': 'parameters params total 110m 340m',
    '参数量': 'parameters params total',
}
STOP = set('the a an is are was were of to and in for with on how what does do it this that used using use'.split())
FORMS = {'trained': 'train', 'training': 'train', 'trains': 'train', 'models': 'model',
         'gpus': 'gpu', 'parameters': 'parameter', 'hyperparameters': 'hyperparameter'}
CHUNK_SELECT = '''SELECT c.*, d.title, d.filename, p.source FROM chunks c JOIN documents d ON d.id=c.document_id
                  JOIN pages p ON p.document_id=c.document_id AND p.page=c.page'''
MAX_CACHED_CHUNKS = 4096
_task_chunks = ContextVar('task_chunks', default=None)


def terms(text):
    return [FORMS.get(token, token) for token in words(text)]


@contextmanager
def reuse_paper_chunks():
    """Reuse token counts only within the current comparison task."""
    scope = _task_chunks.set({})
    try:
        yield
    finally:
        _task_chunks.reset(scope)


def cached_paper_chunks(cache, doc_id):
    if doc_id not in cache:
        budget = MAX_CACHED_CHUNKS - sum(len(chunks) for chunks in cache.values() if chunks is not None)
        cache[doc_id] = None
        if budget:
            with connect() as con:
                count = con.execute('SELECT count(*) FROM (SELECT 1 FROM chunks WHERE document_id=? LIMIT ?)',
                                    (doc_id, budget + 1)).fetchone()[0]
                if count > budget:
                    return None
                rows = con.execute(CHUNK_SELECT + ' WHERE c.document_id IN (?)', (doc_id,)).fetchmany(budget + 1)
            if len(rows) <= budget:
                prepared = []
                for row in rows:
                    tokens = terms(row['text'])
                    prepared.append((row, Counter(tokens), len(tokens)))
                cache[doc_id] = prepared
    return cache[doc_id]


def retrieve(question: str, document_ids: list[str], limit: int = 6, *, max_page: int | None = None,
             section_boosts: dict | None = None, prefer_kinds: list[str] | None = None):
    expanded = question + ' ' + ' '.join(v for k, v in ALIASES.items() if k in question)
    query = set(terms(expanded)) - STOP
    if not query or not document_ids:
        return []
    if section_boosts is None:
        section_boosts = section_boost(question, document_ids)
    cache = _task_chunks.get()
    if cache is not None and len(document_ids) == 1:
        prepared = cached_paper_chunks(cache, document_ids[0])
        if prepared is not None:
            def cached_rows():
                return (chunk for chunk in prepared if max_page is None or chunk[0]['page'] <= max_page)
            return rank_chunks(query, limit, cached_rows, section_boosts, prefer_kinds)

    placeholders = ','.join('?' for _ in document_ids)
    sql = CHUNK_SELECT + f' WHERE c.document_id IN ({placeholders})'
    params = list(document_ids)
    if max_page is not None:
        sql += ' AND c.page<=?'
        params.append(max_page)
    # Stream oversized papers and searches outside a comparison task.
    with connect() as con:
        def streamed_rows():
            for row in con.execute(sql, params):
                tokens = terms(row['text'])
                yield row, tokens, len(tokens)
        return rank_chunks(query, limit, streamed_rows, section_boosts, prefer_kinds)


def rank_chunks(query, limit, rows, section_boosts=None, prefer_kinds=None):
    section_boosts = section_boosts or {}
    prefer_kinds = set(prefer_kinds or ())
    df = Counter()
    total = lengths = 0
    for _, tokens, length in rows():
        total += 1
        lengths += length
        df.update(query.intersection(tokens))
    average = max(lengths / max(total, 1), 1)
    idfs = {token: math.log(1 + (total - df[token] + .5) / (df[token] + .5)) for token in query}
    heap = []
    serial = 0
    for row, tokens, length in rows():
        counts = tokens if isinstance(tokens, Counter) else Counter(tokens)
        score = 0.0
        for token in query.intersection(counts):
            frequency = counts[token]
            score += idfs[token] * frequency * 2.5 / (frequency + 1.5 * (.25 + .75 * length / average))
        # Favor explanatory passages over short section headings.
        if length < 8:
            score *= .3
        # 脚注/参考文献块降权：实测 'H = 768' 只出现在脚注"4H=3072"里，
        # 它和"BERT-Base 的 hidden size 是 768"是两件事，BM25 分不出来。
        # 判据要窄：只认"引用条目"的特征（作者年份式 + arXiv 编号），
        # 早期版本把所有带 URL 的块都降权，结果把首页的 arXiv 编号也压下去了，
        # 问"这篇的 arXiv 编号是多少"反而答不出（v1 的 fc-3 回归）。
        text = (row['text'] or '') if 'text' in (row.keys() if hasattr(row, 'keys') else ()) else ''
        if text:
            urls = text.count('http')
            # 参考文献条目：作者年份式 + arXiv 编号
            is_citation = bool(re.search(r'\.\s+(19|20)\d{2}\.\s', text)) and text.count('arXiv') >= 1
            # 脚注块：连着出现两条以上链接（正文段落极少这样）
            is_footnote = urls >= 2
            if is_citation:
                score *= .5
            elif is_footnote:
                score *= .55
        # 结构加权：问题命中某节标题时，该节内容优先；需要表格数据时优先 table 块。
        keys = row.keys() if hasattr(row, 'keys') else ()
        if 'section' in keys and row['section'] in section_boosts:
            score *= 1 + section_boosts[row['section']]
        if prefer_kinds and 'kind' in keys and row['kind'] in prefer_kinds:
            score *= 1.35
        if score > 0:
            item = (score, serial, dict(row))
            serial += 1
            if len(heap) < limit * 4:
                heapq.heappush(heap, item)
            elif score > heap[0][0]:
                heapq.heapreplace(heap, item)
    results = []
    for score, _, row in sorted(heap, reverse=True):
        # Avoid returning overlapping splits of the same source block.
        if any(x['document_id'] == row['document_id'] and x['page'] == row['page'] and x['bbox'] == json.loads(row['bbox']) for x in results):
            continue
        item = {'id': row['id'], 'document_id': row['document_id'], 'title': row['title'],
                'filename': row['filename'], 'page': row['page'], 'text': row['text'],
                'bbox': json.loads(row['bbox']), 'score': round(score, 3), 'source': row['source'],
                'file_url': f"/api/documents/{row['document_id']}/file#page={row['page']}"}
        # 结构字段：让模型知道这段来自哪一节、属于什么类型（正文/表格/参考文献）。
        # 旧数据无结构时这三个键为 None，下游按无结构处理。
        keys = row.keys()
        if 'block_id' in keys:
            item['block_id'] = row['block_id']
            item['section'] = row['section']
            item['kind'] = row['kind']
        results.append(item)
        if len(results) >= limit:
            break
    return results


def section_boost(question: str, document_ids: list[str]) -> dict:
    """问题里提到某节标题词时，给该节的块加权。

    这是让检索"知道该往哪找"的第一步：模型问"训练硬件"，先看 5.2 节而不是全篇平均。
    """
    q = set(terms(question))
    if not q:
        return {}
    placeholders = ','.join('?' for _ in document_ids)
    with connect() as con:
        rows = con.execute(
            f"SELECT id, section, text, path FROM blocks WHERE document_id IN ({placeholders}) AND kind='heading'",
            document_ids).fetchall()
    boost = {}
    for row in rows:
        title_terms = set(terms(row['text'] or '')) - STOP
        if title_terms and title_terms & q:
            boost[row['section']] = min(len(title_terms & q) * 0.08, 0.24)
    return boost

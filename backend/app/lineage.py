# -*- coding: utf-8 -*-
"""论文脉络：一篇论文自己说"没做完"的事，以及后来者是否真的接上了它。

这里只产出两类东西，都要求有原文依据：

1. **开放问题原句** —— 论文自己在 future work / remains open / we plan to 里说的，
   带页码，可以被引用、可以被核对。
2. **引用关系** —— 某篇论文的参考文献区里是否出现了目标论文的标题。
   边来自那段参考文献原文，不是外部数据库的推断。

**"后来的论文是否解决了它"不在本模块判断。** 那是模型的活，且必须由它自己
读正文取证。工具替模型下结论，等于把幻觉从模型层搬进工具层——更难发现。

为什么不用 OpenAlex 一类引用数据库：实测它对 BERT、Longformer 的
referenced_works 均未收录 "Attention Is All You Need"（BERT 的 50 条里没有），
而 BERT 的 PDF 参考文献里明明写着这一条。外部引用图不完整时，"没查到"
会被误读成"没引用"，这比不用更危险。PDF 里的参考文献是一手证据。
"""
import re

from .db import connect

# 一句话能成为"开放问题候选"的信号词，分值代表它有多明确地承认"没做完"。
OPEN_CUES = (
    (re.compile(r'future work', re.I), 3),
    (re.compile(r'\b(?:we|i) (?:plan|intend|hope|expect) to\b', re.I), 3),
    (re.compile(r'\bremains? (?:open|unclear|unresolved|to be)\b', re.I), 2),
    (re.compile(r'\bleav\w* .{0,60}to (?:future|future work|later work)\b', re.I), 2),
    (re.compile(r'\bopen (?:question|problem|issue|challenge)\b', re.I), 2),
    (re.compile(r'\bfuture (?:research|study|direction|work)\b', re.I), 2),
    (re.compile(r'\bcould be (?:extended|improved|explored|further)\b', re.I), 1),
    (re.compile(r'\bwe do not (?:address|explore|consider)\b', re.I), 1),
    (re.compile(r'\blimitation', re.I), 1),
)

SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z(\[])')
TITLE_SKIP = {'a', 'an', 'the', 'of', 'for', 'and', 'on', 'in', 'to', 'with', 'is'}


def normalize(text):
    """标题/正文归一化：断字拼接 + 小写 + 非字母数字转空格。

    参考文献里的标题常被换行和连字符拆开（"Trans- former"），
    不先拼回去就永远匹配不上。
    """
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text or '').lower()
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9]+', ' ', text)).strip()


def sentences(text):
    text = re.sub(r'\s+', ' ', text or '')
    return [part.strip() for part in SENTENCE_SPLIT.split(text) if part.strip()]


def open_problems(document_id, limit=3):
    """从论文正文里挑出它自己承认的未完成事项。

    只从非参考文献区取：参考文献里也常有 "future work" 字样（别的论文标题），
    那些不是这篇论文的看法。
    """
    with connect() as con:
        rows = con.execute(
            "SELECT page, section, text FROM chunks WHERE document_id=? "
            "AND COALESCE(kind,'paragraph') NOT IN ('reference','footer') ORDER BY page",
            (document_id,)).fetchall()

    scored = {}
    for row in rows:
        parts = sentences(row['text'])
        for index, sentence in enumerate(parts):
            size = len(sentence)
            if size < 45 or size > 420:
                continue
            best = max(((score, cue) for pattern, score in OPEN_CUES
                        if (cue := pattern.search(sentence))), default=None, key=lambda x: x[0])
            if best is None:
                continue
            score, cue = best
            quote = re.sub(r'\s+', ' ', sentence).strip()
            # "We plan to investigate this approach further" 本身没有信息量：
            # "this approach" 指的是上一句。把上一句带上，这句才能独立成立，
            # 也才能让模型/读者知道到底要研究什么（实测 Transformer 4 节就是这样）。
            if re.search(r'\b(this|these|such|it|that)\b', quote, re.I) and len(quote) < 240:
                # 指代常连着出现（"This would … this approach"），往前最多补两句，
                # 直到遇到一句不以指代开头的话为止。
                start = index - 1
                for _ in range(2):
                    if start < 0:
                        break
                    previous = re.sub(r'\s+', ' ', parts[start]).strip()
                    if not 40 <= len(previous) <= 320 or len(quote) + len(previous) > 520:
                        break
                    quote = f'{previous} {quote}'
                    start -= 1
                    if not re.match(r'^(this|these|such|it|that)\b', previous, re.I):
                        break
            key = normalize(quote)
            if key in scored:
                continue
            scored[key] = {'page': row['page'], 'section': row['section'], 'quote': quote,
                           'cue': cue.group(0).lower(), 'score': score}
    ranked = sorted(scored.values(), key=lambda item: (-item['score'], item['page']))
    return ranked[:limit]


def reference_entries(document_id):
    with connect() as con:
        rows = con.execute(
            "SELECT id, page, text FROM chunks WHERE document_id=? AND kind='reference' "
            "ORDER BY page", (document_id,)).fetchall()
    return [(row['page'], row['text'] or '', row['id']) for row in rows]


def cites(title, entries):
    """看某篇论文的参考文献里是否出现目标标题。

    返回 None 表示"无法判断"（这篇的参考文献区没解析出来），不是"没引用"。
    两者必须分开：把解析失败当成"没引用"，会让结论凭空变强。
    """
    if not entries:
        return {'cited': None, 'why': '这篇论文的参考文献区没有解析出来，无法核对'}
    key = normalize(title)
    words = [w for w in key.split() if w not in TITLE_SKIP]
    if len(words) < 3:
        return {'cited': None, 'why': f'标题「{title}」过短，不足以在参考文献中定位'}
    for page, text, chunk_id in entries:
        body = normalize(text)
        for probe in (key, ' '.join(words[:5]), ' '.join(words[:4])):
            if probe in body:
                # 引句取命中的那条参考文献原文，而不是整个 chunk 的开头 ——
                # 一条 chunk 里常挤着三四条文献，从开头截会指向别人。
                return {'cited': True, 'page': page, 'quote': _excerpt(text, probe),
                        'chunk_id': chunk_id}
    return {'cited': False, 'page': None, 'quote': ''}


def _excerpt(text, probe, width=240):
    """取参考文献里命中标题的那一条，作为可核对的引句。

    标题在条目中间时，单取那一句只剩 "Attention is all you need."，
    看不出作者和年份，核对价值就没了。所以带上前面一句（作者、年份常在那里）。
    """
    parts = sentences(text)
    for index, sentence in enumerate(parts):
        if probe in normalize(sentence):
            start = max(0, index - 1)
            return ' '.join(parts[start:index + 1])[:width]
    flat = re.sub(r'\s+', ' ', text or '').strip()
    return flat[:width]


def library_documents(exclude=()):
    with connect() as con:
        rows = con.execute(
            "SELECT id, title, arxiv_id FROM documents WHERE archived=0 "
            "AND status IN ('ready','partial') ORDER BY created_at").fetchall()
    return [{'document_id': row['id'], 'title': row['title'], 'arxiv_id': row['arxiv_id']}
            for row in rows if row['id'] not in exclude]


def build(document_id, other_ids=None, topic=None, arxiv_search=None, limit=4):
    """组装一份脉络报告。结构给前端画图，文本给模型读。"""
    with connect() as con:
        row = con.execute('SELECT id,title,arxiv_id FROM documents WHERE id=?', (document_id,)).fetchone()
    if row is None:
        return {'degraded': f'找不到论文 {document_id}', 'evidence': []}

    target = {'document_id': row['id'], 'title': row['title'] or '',
              'arxiv_id': row['arxiv_id'] or ''}
    problems = open_problems(document_id)

    evidence = [{
        'id': f'lin-{document_id}-{item["page"]}-{index}',
        'document_id': document_id, 'page': item['page'], 'section': item['section'],
        'text': item['quote'], 'kind': 'open_problem', 'source': 'lineage',
        'title': target['title'],
    } for index, item in enumerate(problems, 1)]

    # 要检查"是否引用"的对象：指定的优先，否则用库里其他论文
    pool = library_documents(exclude={document_id})
    if other_ids:
        wanted = [str(i).strip() for i in other_ids if str(i).strip()]
        pool = [item for item in pool if item['document_id'] in wanted] or pool[:len(wanted)]

    successors = []
    for item in pool[:limit]:
        entries = reference_entries(item['document_id'])
        hit = cites(target['title'], entries)
        successor = {**item, 'cites_target': hit.get('cited'),
                     'quote': hit.get('quote', ''), 'page': hit.get('page'),
                     'why': hit.get('why', '')}
        # 命中的参考文献原文也要成为证据，否则前端"点原文"没有落脚点，
        # 用户只能看到一段我截出来的文字，无法跳到那篇论文的第 11 页核对。
        if hit.get('cited') and hit.get('chunk_id'):
            successor['evidence_id'] = f'cite-{hit["chunk_id"]}'
            evidence.append({'id': successor['evidence_id'],
                             'document_id': item['document_id'], 'page': hit['page'],
                             'section': 'references', 'text': hit.get('quote') or '',
                             'kind': 'citation_entry', 'source': 'lineage',
                             'title': item['title']})
        successors.append(successor)

    external = []
    note = ''
    if topic and arxiv_search:
        try:
            external = [hit for hit in (arxiv_search(topic) or [])
                        if normalize(hit.get('title', '')) != normalize(target['title'])][:limit]
            for hit in external:
                hit['in_library'] = next((d['document_id'] for d in library_documents()
                                          if normalize(d['title']) == normalize(hit.get('title', ''))), None)
        except Exception as exc:  # noqa: BLE001
            note = f'arXiv 检索失败：{exc}'
    elif not topic:
        note = '未提供 topic，因此没有检索库外候选；如需追到库外论文，先用 search_arxiv。'

    lines = [f'目标论文：《{target["title"]}》']
    if problems:
        lines.append('它自己留下的开放问题：')
        for index, item in enumerate(problems, 1):
            lines.append(f'  [{index}] 第 {item["page"]} 页「{item["cue"]}」：{item["quote"]}')
    else:
        lines.append('原文里没有找到 future work / remains open 一类的自述，'
                     '不能替它编一个"开放问题"。')
    if successors:
        lines.append('库内其他论文是否引用了它（依据是该论文参考文献区的原文）：')
        for item in successors:
            mark = {True: '引用', False: '未出现', None: '无法核对'}[item['cites_target']]
            lines.append(f'  - 《{item["title"]}》 [{mark}]'
                         + (f' 第 {item["page"]} 页：{item["quote"][:120]}' if item['quote'] else ''))
    if external:
        lines.append('库外候选（arXiv 检索，需下载正文才能取证）：')
        for hit in external:
            lines.append(f'  - {hit.get("id")} {hit.get("title")}'
                         + ('（已在库中）' if hit.get('in_library') else ''))
    lines.append('注意：引用关系只说明"它读过这篇"，不等于"它解决了这个问题"。'
                 '要判断是否解决，必须读那篇论文的正文，并给出原文依据。')
    if note:
        lines.append(note)

    result = {'evidence': evidence,
              'lineage': {'target': target, 'open_problems': problems,
                          'successors': successors, 'external': external, 'note': note},
              'text': '\n'.join(lines)}
    if not problems:
        # 不写降级说明，模型会以为工具坏了、换个参数反复重试（实测连试 3 次）。
        # 说清"这篇里确实没有这类自述"，它才知道该换的是找法，而不是参数。
        result['degraded'] = ('这篇论文的正文里没有解析到 future work / remains open 一类的自述。'
                              '可能是这篇确实没写，也可能只解析了部分页——'
                              '可以改用 read_section 读结语章节，或直接 search_evidence 找 conclusion。')
    return result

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


# 引用编号：单独一个 [11]，或组合 [3, 7, 11]。两者都要能读出来。
CITATION_ONE = re.compile(r'\[(\d{1,3})\]')
CITATION_GROUP = re.compile(r'\[\s*\d+(?:\s*[,–—-]\s*\d+)+\s*\]')
AUTHOR_YEAR_YEAR = re.compile(r'\b(?:19|20)\d{2}\b')
# 引用语境：这三类能说明"它用这篇文献做了什么"，比"列在参考文献里"有信息量。
CONTRAST = re.compile(r'\b(outperform\w*|better than|unlike|in contrast|compared (?:to|with)|'
                      r'superior|improv\w* over)\b', re.I)
BASIS = re.compile(r'\b(build(?:s|ing)? on|extend\w*|follow\w*|inspired by|based on|'
                   r'motivat\w*|adapt\w*|generaliz\w*)\b', re.I)
DATA = re.compile(r'\b(dataset|corpus|benchmark|toolkit|library|implementation)\b', re.I)


def _markers(sentence):
    found = {int(x) for x in CITATION_ONE.findall(sentence)}
    for group in CITATION_GROUP.findall(sentence):
        found |= {int(x) for x in re.findall(r'\d+', group)}
    return found


def entry_marker(entries, title):
    """找目标标题在参考文献区里的条目编号和原文。

    编号是连接"参考文献条目"与"正文引用"的唯一线索。取不到编号就不能断言
    引用强度——那是猜，不是证据。
    """
    key = normalize(title)
    words = [w for w in key.split() if w not in TITLE_SKIP]
    if len(words) < 3:
        return None
    for page, text, chunk_id in entries:
        body = normalize(text)
        for probe in (key, ' '.join(words[:5]), ' '.join(words[:4])):
            if probe in body:
                match = re.match(r'\s*\[(\d{1,3})\]', text or '')
                return {'marker': int(match.group(1)) if match else None,
                        'page': page, 'quote': _excerpt(text, probe),
                        'chunk_id': chunk_id, 'text': text or ''}
    return None


def citation_contexts(document_id, marker, limit=4):
    """正文里引用某条文献的句子，带上语境类型和同句引用数。

    cited_together 是判断"应付式引用"的主要依据：一句话里并列引了 3 篇以上，
    通常是罗列，没有对单篇的具体评价；只引 1-2 篇则往往有实际描述。
    """
    with connect() as con:
        rows = con.execute(
            "SELECT page, section, text FROM chunks WHERE document_id=? "
            "AND COALESCE(kind,'paragraph') NOT IN ('reference','footer') ORDER BY page",
            (document_id,)).fetchall()
    hits = []
    for row in rows:
        for sentence in sentences(row['text']):
            markers = _markers(sentence)
            if marker not in markers:
                continue
            kind = 'mention'
            if CONTRAST.search(sentence):
                kind = 'contrast'
            elif BASIS.search(sentence):
                kind = 'basis'
            elif DATA.search(sentence):
                kind = 'data'
            hits.append({'page': row['page'], 'section': row['section'],
                         'quote': re.sub(r'\s+', ' ', sentence).strip()[:300],
                         'kind': kind, 'cited_together': len(markers)})
            if len(hits) >= limit:
                return hits
    return hits


def author_year_probe(entry):
    """作者-年份制（ACL / APA）的引用探测。

    不是所有论文都用 [11] 这种数字引用：BERT 的参考文献就是按作者字母排序、
    正文写 (Vaswani et al., 2017)。只做编号制会让这类论文全部判成"无法评估"，
    功能等于没做。
    """
    first = re.split(r',', entry or '')[0]
    first = re.split(r'\band\b', first)[0]
    words = re.findall(r'[A-Z][\w\-\.]*', first)
    years = [match.group(0) for match in AUTHOR_YEAR_YEAR.finditer(entry or '')]
    if not words or not years:
        return None
    surname = words[-1].strip('.')
    if len(surname) < 3:
        return None
    # 不能用 [^.]：正文引用写作 "Vaswani et al., 2017"，中间就有句点。
    # 这里已经是单句范围（sentences() 切过），. 不会跨到别的句子。
    pattern = re.compile(rf'\b{re.escape(surname)}\b.{{0,30}}?\b{years[0]}\b', re.I)
    return {'surname': surname, 'year': years[0], 'pattern': pattern}


def author_year_contexts(document_id, probe, limit=4):
    with connect() as con:
        rows = con.execute(
            "SELECT page, section, text FROM chunks WHERE document_id=? "
            "AND COALESCE(kind,'paragraph') NOT IN ('reference','footer') ORDER BY page",
            (document_id,)).fetchall()
    hits = []
    for row in rows:
        for sentence in sentences(row['text']):
            if not probe['pattern'].search(sentence):
                continue
            kind = 'mention'
            if CONTRAST.search(sentence):
                kind = 'contrast'
            elif BASIS.search(sentence):
                kind = 'basis'
            elif DATA.search(sentence):
                kind = 'data'
            hits.append({'page': row['page'], 'section': row['section'],
                         'quote': re.sub(r'\s+', ' ', sentence).strip()[:300],
                         'kind': kind,
                         # 作者-年份制下"同句引了几篇"用年份出现次数近似
                         'cited_together': max(1, len(AUTHOR_YEAR_YEAR.findall(sentence)))})
            if len(hits) >= limit:
                return hits
    return hits


def citation_weight(document_id, title):
    """这条引用有多少含金量：实质引用 / 顺带提及 / 只列在参考文献表里。

    官方赛题模块四要求"具备引用含金量筛选机制，自动剔除应付式引用"。
    判据全部落在原文上，可核对：
    - 正文从未引用该编号 → listed_only（最典型的应付式）；
    - 正文引用但同句并列 3 篇以上、且无对比/承袭/数据语境 → passing；
    - 其余 → substantive。
    取不到编号时返回 unknown，不硬判——把"没法判断"说成"引用很弱"是另一种幻觉。
    """
    entries = reference_entries(document_id)
    hit = entry_marker(entries, title)
    if hit is None:
        return {'weight': None, 'marker': None,
                'why': '该论文参考文献区里没有找到这个标题，无法评估引用强度'}
    marker = hit['marker']
    if marker is None:
        # 必须先取 quote：一个 reference chunk 里常挤着三四条文献，
        # 用整块文本会提取到相邻条目的作者（实测拿到 "Sun 2018" 而不是 "Vaswani 2017"）。
        probe = author_year_probe(hit.get('quote') or '')
        if probe is None:
            return {'weight': 'unknown', 'marker': None, 'entry_page': hit['page'],
                    'quote': hit.get('quote', ''),
                    'why': '参考文献条目既无编号、也提取不出作者与年份，无法与正文对上'}
        contexts = author_year_contexts(document_id, probe)
        scheme = f'作者-年份制（{probe["surname"]} {probe["year"]}）'
    else:
        contexts = citation_contexts(document_id, marker)
        scheme = f'编号制（[{marker}]）'
    if not contexts:
        return {'weight': 'listed_only', 'marker': marker, 'entry_page': hit['page'],
                'quote': hit.get('quote', ''), 'contexts': [],
                'why': f'第 {hit["page"]} 页参考文献列出了它（{scheme}），但正文从未引用——'
                       f'属于陈列式引用'}
    substantive = [item for item in contexts
                   if item['kind'] in ('contrast', 'basis') or item['cited_together'] <= 2]
    cited_in = '、'.join(str(item['page']) for item in contexts[:3])
    if substantive:
        return {'weight': 'substantive', 'marker': marker, 'entry_page': hit['page'],
                'quote': hit.get('quote', ''), 'contexts': contexts,
                'why': f'正文第 {cited_in} 页有具体引用（{scheme}，语境 '
                       f'{", ".join(i["kind"] for i in contexts[:3])}）'}
    return {'weight': 'passing', 'marker': marker, 'entry_page': hit['page'],
            'quote': hit.get('quote', ''), 'contexts': contexts,
            'why': f'正文第 {cited_in} 页提到（{scheme}），但同句并列引用 '
                   f'{contexts[0]["cited_together"]} 篇，且无对比/承袭语境——顺带提及'}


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
        # 引用了 ≠ 认真引用了。官方模块四要求剔除应付式引用，这里给每条边算含金量。
        if hit.get('cited'):
            successor['citation'] = citation_weight(item['document_id'], target['title'])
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

    # 官方模块五还要求"结合时间线自动排除已被后续论文解决的旧 idea"。判定本身放在
    # future_work 里（引用图谱面板用的是同一套），这里只把结论贴到对应的开放问题上。
    # 函数内导入：future_work 依赖本模块的 open_problems，模块级互相导入会成环。
    from . import future_work
    corpus = [{'id': document_id, 'title': target['title'], 'arxiv_id': target['arxiv_id']}]
    corpus += [{'id': item['document_id'], 'title': item['title'], 'arxiv_id': item.get('arxiv_id')}
               for item in successors]
    judged = future_work.build(corpus, future_work.citers_from_successors(document_id, successors))
    verdicts = {idea['quote']: idea for idea in judged['ideas']}
    for item in problems:
        item['status'] = verdicts.get(item['quote']) or {'verdict': 'unchecked', 'solved_by': [],
                                                        'still_open_in': [], 'examined': [],
                                                        'why': '这一条的信息词太少，无法与后续论文比对，不判。'}

    lines = [f'目标论文：《{target["title"]}》']
    if problems:
        lines.append('它自己留下的开放问题：')
        # partial 必须在这里登记：漏一个键就是 KeyError，而它恰恰是"做了一半"这种
        # 最容易被写成"已解决"的情形（Transformer 的多模态那条）。
        marks = {'solved': '已被后续论文解决', 'partial': '部分已解决',
                 'open': '仍开放', 'unchecked': '无法判定'}
        for index, item in enumerate(problems, 1):
            status = item['status']
            lines.append(f'  [{index}] 第 {item["page"]} 页「{item["cue"]}」：{item["quote"]}')
            lines.append(f'      时间线：{marks[status["verdict"]]}（{status["why"]}）' if item.get('status')
                         else f'      时间线：{marks["unchecked"]}')
            for hit in status['solved_by']:
                lines.append(f'      证据：《{hit["title"]}》（{hit["timeline"]}）第 {hit["page"]} 页：'
                             f'{hit["quote"][:160]}')
    else:
        lines.append('原文里没有找到 future work / remains open 一类的自述，'
                     '不能替它编一个"开放问题"。')
    if successors:
        lines.append('库内其他论文是否引用了它（依据是该论文参考文献区的原文）：')
        for item in successors:
            mark = {True: '引用', False: '未出现', None: '无法核对'}[item['cites_target']]
            weight = (item.get('citation') or {}).get('weight')
            tag = {'substantive': '｜实质引用', 'passing': '｜顺带提及',
                   'listed_only': '｜仅列参考文献', 'unknown': '｜强度无法判定'}.get(weight, '')
            lines.append(f'  - 《{item["title"]}》 [{mark}{tag}]'
                         + (f' 第 {item["page"]} 页：{item["quote"][:120]}' if item['quote'] else ''))
    if external:
        lines.append('库外候选（arXiv 检索，需下载正文才能取证）：')
        for hit in external:
            lines.append(f'  - {hit.get("id")} {hit.get("title")}'
                         + ('（已在库中）' if hit.get('in_library') else ''))
    lines.append('注意：引用关系只说明"它读过这篇"，不等于"它解决了这个问题"。'
                 '上面的"已解决"是按词面证据判的：后续论文正文里有一句成果句与这条方向共用'
                 '至少两个实词（含一个成短语的重合），且之后再没有论文把它列为未来工作。'
                 '判不准的地方一律写"无法判定"，并列出查过哪几篇 —— 证据和判法都在上面，可以人工推翻。')
    if note:
        lines.append(note)

    result = {'evidence': evidence,
              'lineage': {'target': target, 'open_problems': problems,
                          'successors': successors, 'external': external, 'note': note,
                          'future_work': judged['summary']},
              'text': '\n'.join(lines)}
    if not problems:
        # 不写降级说明，模型会以为工具坏了、换个参数反复重试（实测连试 3 次）。
        # 说清"这篇里确实没有这类自述"，它才知道该换的是找法，而不是参数。
        result['degraded'] = ('这篇论文的正文里没有解析到 future work / remains open 一类的自述。'
                              '可能是这篇确实没写，也可能只解析了部分页——'
                              '可以改用 read_section 读结语章节，或直接 search_evidence 找 conclusion。')
    return result

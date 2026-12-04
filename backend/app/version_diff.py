"""同一论文不同版本（v1 / v7）的差异对比。

为什么需要它：arXiv 上一篇论文常有 6~8 个版本，读者引用时看到的是最新版，
但别人写综述时读的可能是 v1。两版之间的差别不是"文字润色"——新增实验、
改数据、补一节相关工作、参考文献整体重编号，都会让"同一句话"看起来变了。
这件事只能靠机器做：人眼对 15 页论文逐版比对是不现实的。

为什么按「句子」而不是按「块」对齐（实测结论，不是理论选择）：
v1 切出 102 块、v7 切出 113 块，同一段落在两版的块边界不同（v1 把
"3.1 Encoder and Decoder Stacks" 标题与小节正文并成一块，v7 分成两块）。
按块序列对齐时块数一错位，整段就被判成「删除 + 新增」。块级一致率只有
0.45，句子级能到 0.75 以上。
"""
import difflib
import json
import re
from collections import OrderedDict

from .db import connect

# 页眉页脚是 arXiv 水印和页码，两版必然不同，收进来等于制造噪声。
SKIP_KIND = {'footer'}
# 标题/图注/公式/表格/文献条目本身就是最小语义单元，切句只会制造假变化。
ATOMIC_KIND = {'title', 'heading', 'caption', 'formula', 'table', 'figure', 'reference'}

HYPHEN = re.compile(r'[\u2010-\u2015\u2212]')
# 排版连字：v1 用 U+FB01(ﬁ) 等单字形，v7 换成普通 f+i。
# 不归一会被当成"整句改写"，实测在 v1/v7 上制造了大批假变化。
LIGATURES = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
             '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}
# 句末标点 + 空白 + 大写/数字/左括号开头，才认为换句（避开 "Fig. 3" "e.g. x"）
SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(\[])')
MIN_SENT = 15
# 引用编号：[12] [5, 2, 31] [16–18]。v1→v7 参考文献表变动会让编号整体偏移，
# 不归一的话「[12] 变 [13]」会把整句判成改写，淹没真正的内容修订。
CITATION = re.compile(r'\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]')

# 相似度低于这个值就不认作"同一句话被改写"，避免把相邻两句硬配成一对。
DEFAULT_THRESHOLD = 0.60


def norm(text: str) -> str:
    """归一化：只留小写字母、数字、汉字。

    PDF 换行会在词中插空格，连字符在不同版本可能是 U+2010/连字符/减号，
    标点和空白一律去掉后比较，否则同一个句子会被判成"改过"。
    """
    text = ''.join(LIGATURES.get(ch, ch) for ch in (text or '').lower())
    text = HYPHEN.sub('-', text)
    # 行末断词："transduc- tion" 是同一个词被折行拆开，两版折行位置不同。
    text = re.sub(r'-\s+', '', text)
    text = re.sub(r'[^a-z0-9\u4e00-\u9fff]+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def key_of(text: str) -> str:
    """对齐用的键：先把引用编号抹成占位符，再归一。

    norm 相同 → 原文一字未动；key 相同而 norm 不同 → 只改了引用编号。
    这两种要分开报，否则「重构」和「重编号」混成一个数字，说服力全无。

    顺序不能反：norm 会把 `[` `]` 当标点去掉，之后再找引用正则就永远匹配不到。
    """
    return norm(CITATION.sub(' [ref] ', text or ''))


def can_join(prev: dict, cur: dict, heights: dict | None = None) -> bool:
    """判断前一块末尾是否被块边界硬切断了句子。

    同页要求同栏；**允许跨一页**（段落被分页切断很常见，v1 就有这么一句：
    第 1 页末 "...factorization tricks [19] and conditional"，第 2 页首
    "computation [29], while also improving..."）。跨页必须满足几何约束——
    上一块贴页底、这一块贴页顶——否则只是"两段不相干的文字恰好一前一后"。
    """
    if prev['kind'] in ATOMIC_KIND or cur['kind'] in ATOMIC_KIND:
        return False
    gap = cur['page'] - prev['page']
    if gap not in (0, 1):
        return False
    if prev['section'] != cur['section']:
        return False
    if gap == 0 and prev['column'] != cur['column']:
        return False
    if gap == 1:
        heights = heights or {}
        old_height, new_height = heights.get(prev['page']), heights.get(cur['page'])
        if not old_height or not new_height:
            return False
        old_box, new_box = prev.get('bbox'), cur.get('bbox')
        if not old_box or not new_box:
            return False
        if old_box[3] < 0.7 * old_height or new_box[1] > 0.3 * new_height:
            return False
    tail = (prev['text'] or '').rstrip()
    head = (cur['text'] or '').lstrip()
    if not tail or not head or tail[-1] in '.!?:':
        return False
    return head[0].islower() or head[0] in ',(;'


# 脚注/作者贡献行：双栏排版里它们常被排在正文中间（v1 的 "∗Equal contribution."
# 就夹在第 1 页那半句和下一页之间），会把同一句的续写挡在拼接链之外。
FOOTNOTE = re.compile(r'equal contribution|work performed while|[\w.+-]+@[\w-]+\.[\w.]+', re.I)
FOOTNOTE_MARK = '∗†‡§¶'


def is_footnote(block: dict) -> bool:
    """识别脚注块。只用于"不要让它挡住句子续接"，不用于删除它们。"""
    text = (block.get('text') or '').strip()
    if not text:
        return False
    head = text[:160]
    if head[0] in FOOTNOTE_MARK:
        return True
    return bool(FOOTNOTE.search(head))


def merge_flow(blocks: list[dict], heights: dict | None = None) -> list[dict]:
    """把被块边界切断的句子接回去。

    实测 v1 有一句在 "…and conditional" 处被截断，v7 是完整一句
    （到 "…in case of the latter"）。按块切句时两个半句各自成单元，
    对齐永远配不上，只能判成「删一句 + 加一句」。
    脚注块先摘出去再拼——它们会被排进正文序列中间，卡住续接。
    """
    merged: list[dict] = []
    for block in blocks:
        prev = merged[-1] if merged else None
        if prev and can_join(prev, block, heights):
            prev = dict(prev)
            prev['text'] = (prev['text'] or '').rstrip() + ' ' + (block['text'] or '').lstrip()
            merged[-1] = prev
            continue
        merged.append(dict(block))
    return merged


def _split_units(block: dict) -> list[dict]:
    """把一块切成句子级单元（原子块整块保留）。"""
    text = block.get('text') or ''
    if block['kind'] in ATOMIC_KIND:
        parts = [text]
    else:
        parts = [part for part in SENT_SPLIT.split(text) if len(part.strip()) >= MIN_SENT]
        if not parts:
            parts = [text]
    units = []
    for part in parts:
        key = norm(part)
        if not key:
            continue
        units.append({'page': block['page'], 'seq': block['seq'], 'kind': block['kind'],
                      'section': block['section'], 'block_id': block['block_id'],
                      'text': part.strip(), 'norm': key, 'key': key_of(part)})
    return units


def load_units(doc_id: str) -> list[dict]:
    """从库里读出「句子级单元」序列，每个单元记住它来自哪页、哪节、哪块。

    直接从结构层读，不重新解析 PDF：两版都已经入库过，重解析一遍既慢又会
    因为解析器版本不同引入差异——比对的基准必须是同一套结构层。
    """
    with connect() as con:
        rows = con.execute(
            'SELECT id, page, seq, kind, text, section, column_no, bbox FROM blocks '
            'WHERE document_id=? ORDER BY page, seq', (doc_id,)).fetchall()
        heights = {row['page']: row['height'] for row in
                   con.execute('SELECT page, height FROM pages WHERE document_id=?', (doc_id,))}
    body, notes = [], []
    for row in rows:
        if row['kind'] in SKIP_KIND or not (row['text'] or '').strip():
            continue
        block = {'block_id': row['id'], 'page': row['page'], 'seq': row['seq'],
                 'kind': row['kind'], 'text': row['text'] or '',
                 'section': row['section'] or '', 'column': row['column_no'],
                 'bbox': json.loads(row['bbox']) if row['bbox'] else None}
        (notes if is_footnote(block) else body).append(block)
    units = [unit for block in merge_flow(body, heights) for unit in _split_units(block)]
    # 脚注不参与拼接，但仍然是单元：v7 新增的作者贡献九句是真实变更，
    # 悄悄删掉等于替用户决定"这不重要"。
    units += [unit for block in notes for unit in _split_units(block)]
    units.sort(key=lambda unit: (unit['page'], unit['seq']))
    return units


def ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def pair_region(olds: list[dict], news: list[dict], threshold: float = DEFAULT_THRESHOLD):
    """replace 区里两两配对：相似度最高的先绑，剩下的判新增/删除。

    不能按位置硬配：一版多插一句，后面就整体错位了。
    """
    pairs = []
    for i, old in enumerate(olds):
        for j, new in enumerate(news):
            score = ratio(old['norm'], new['norm'])
            if score >= threshold:
                pairs.append((score, i, j))
    pairs.sort(reverse=True)
    used_old: set[int] = set()
    used_new: set[int] = set()
    matched = []
    for score, i, j in pairs:
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        matched.append((i, j, score))
    removed = [olds[i] for i in range(len(olds)) if i not in used_old]
    added = [news[j] for j in range(len(news)) if j not in used_new]
    return matched, removed, added


def diff(left: list[dict], right: list[dict], threshold: float = DEFAULT_THRESHOLD):
    """用 key（引用归一）对齐，再用 norm 区分「内容改了」和「只改了编号」。"""
    matcher = difflib.SequenceMatcher(a=[unit['key'] for unit in left],
                                      b=[unit['key'] for unit in right], autojunk=False)
    changes: list[dict] = []
    same = 0
    renumbered = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            same += i2 - i1
            renumbered += sum(1 for i in range(i2 - i1)
                              if left[i1 + i]['norm'] != right[j1 + i]['norm'])
            continue
        if tag == 'delete':
            changes += [{'type': 'removed', 'old': unit, 'new': None, 'score': 0.0}
                        for unit in left[i1:i2]]
            continue
        if tag == 'insert':
            changes += [{'type': 'added', 'old': None, 'new': unit, 'score': 0.0}
                        for unit in right[j1:j2]]
            continue
        matched, removed, added = pair_region(left[i1:i2], right[j1:j2], threshold)
        for i, j, score in matched:
            old, new = left[i1 + i], right[j1 + j]
            # 落在 replace 区但 key 完全相同：只是被前后插入/删除挤得错位，
            # 不是改写。不救回来，「ﬁ 变 fi」这类会一直混在修订里。
            if old['key'] == new['key']:
                same += 1
                if old['norm'] != new['norm']:
                    renumbered += 1
                continue
            changes.append({'type': 'changed', 'old': old, 'new': new, 'score': round(score, 3)})
        changes += [{'type': 'removed', 'old': unit, 'new': None, 'score': 0.0} for unit in removed]
        changes += [{'type': 'added', 'old': None, 'new': unit, 'score': 0.0} for unit in added]
    return changes, same, renumbered


def group(changes: list[dict]) -> list[dict]:
    """把连续的同类变化并成片段，避免一句一条刷屏。"""
    out: list[dict] = []
    for item in changes:
        unit = item['new'] or item['old']
        if out and out[-1]['type'] == item['type'] and out[-1]['section'] == unit['section']:
            out[-1]['items'].append(item)
        else:
            out.append({'type': item['type'], 'section': unit['section'],
                        'page': unit['page'], 'items': [item]})
    return out


def sections(changes: list[dict]) -> list[dict]:
    """按小节汇总修订密度。

    单看"改了 118 句"对研究者没用；他会想知道"改的是不是我要引的那一节"。
    这是本模块真正回答的问题，所以它排在最前面。
    """
    buckets: dict[str, dict] = OrderedDict()
    for item in changes:
        unit = item['new'] or item['old']
        name = (unit['section'] or '').strip() or '（无小节标题）'
        bucket = buckets.setdefault(name, {'section': name, 'changed': 0, 'added': 0,
                                           'removed': 0, 'page_old': None, 'page_new': None})
        bucket[item['type']] += 1
        if item['old']:
            bucket['page_old'] = item['old']['page'] if bucket['page_old'] is None else bucket['page_old']
        if item['new']:
            bucket['page_new'] = item['new']['page'] if bucket['page_new'] is None else bucket['page_new']
    rows = list(buckets.values())
    for row in rows:
        row['total'] = row['changed'] + row['added'] + row['removed']
    rows.sort(key=lambda row: -row['total'])
    return rows


WORD = re.compile(r'\S+|\s+')


def word_segments(old: str, new: str) -> dict:
    """把「改写」拆成两侧的词级序列，供界面标出真正改了哪几个词。

    v1→v7 的改写里有大量这种：整句只换了一个短语（"in an encoder-decoder
    configuration" → "that include an encoder and a decoder"）。并排贴两段
    长句，读者得自己用眼睛找差别——那还不如不做。所以差异必须落到词上。

    按 `\\S+|\\s+` 切（连空白一起留），拼接后能还原原句的排版。
    """
    left_tokens = WORD.findall(old or '')
    right_tokens = WORD.findall(new or '')
    matcher = difflib.SequenceMatcher(a=left_tokens, b=right_tokens, autojunk=False)
    left, right = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            left.append({'t': 'same', 'text': ''.join(left_tokens[i1:i2])})
            right.append({'t': 'same', 'text': ''.join(right_tokens[j1:j2])})
            continue
        if i2 > i1:
            left.append({'t': 'del', 'text': ''.join(left_tokens[i1:i2])})
        if j2 > j1:
            right.append({'t': 'ins', 'text': ''.join(right_tokens[j1:j2])})
    return {'old': left, 'new': right}


def _unit_view(unit: dict | None) -> dict | None:
    if not unit:
        return None
    return {'page': unit['page'], 'section': unit['section'], 'kind': unit['kind'],
            'block_id': unit['block_id'], 'text': unit['text']}


# 需要翻译的块：这些块里承载的是"意思"。
BODY_KIND = {'paragraph', 'list'}
# 正文块少于这个数的条目不算"一个版本"：只有标题和一句摘要的 PDF
# （抓下来的封面页、只存了首段的样本）拉进版本列表只会制造噪声。
MIN_BODY_BLOCKS = 3


def body_overlap(left: list[dict], right: list[dict]) -> float | None:
    """正文句子重合度：判断"这两篇到底是不是同一篇论文"。

    不能拿整体一致率来判断：每篇论文都有 "Abstract" "References" 这种恒同标题，
    两篇毫不相干的论文也能凑出一致率，看上去还挺合理。用正文句子集合的重合率
    才诚实——同一篇论文的不同版本，正文大部分句子是逐字相同的。
    """
    old_keys = {unit['key'] for unit in left if unit['kind'] in BODY_KIND}
    new_keys = {unit['key'] for unit in right if unit['kind'] in BODY_KIND}
    if not old_keys or not new_keys:
        return None
    return round(len(old_keys & new_keys) / max(1, min(len(old_keys), len(new_keys))), 3)


def document_meta(doc_id: str) -> dict | None:
    with connect() as con:
        row = con.execute('SELECT id,title,filename,version,page_count,arxiv_id '
                          'FROM documents WHERE id=?', (doc_id,)).fetchone()
    return dict(row) if row else None


def siblings(doc_id: str) -> list[dict]:
    """找出库里同一篇论文的其他版本。

    arXiv 同一篇论文的 pk 是「标题相同、版本号不同」，但用户下载时文件名
    可能完全不同（attention.pdf / 1706.03762v7.pdf），所以先按 arxiv_id 找，
    再按标题归一化兜底——标题是跨版本最稳定的字段。
    """
    target = document_meta(doc_id)
    if not target:
        return []
    title = norm(target['title'])
    with connect() as con:
        # 不筛 archived：库里"保留新版、归档旧版"是正常的整理操作，
        # 归档掉的那一版恰恰是最该拿来对比的（从哪里改过来的）。
        rows = con.execute('SELECT id,title,filename,version,page_count,arxiv_id,archived,'
                           "  (SELECT COUNT(*) FROM blocks WHERE blocks.document_id = documents.id "
                           "     AND blocks.kind IN ('paragraph','list')) AS body "
                           'FROM documents').fetchall()
    found = []
    for row in rows:
        if row['id'] == doc_id or (row['body'] or 0) < MIN_BODY_BLOCKS:
            continue
        same_id = target.get('arxiv_id') and row['arxiv_id'] == target['arxiv_id']
        same_title = norm(row['title']) == title and len(title) > 8
        if not (same_id or same_title):
            continue
        item = dict(row)
        item['reason'] = 'arXiv 编号相同' if same_id else '标题相同'
        found.append(item)
    found.sort(key=lambda item: item.get('version') or 0)
    return found


def build(old_id: str, new_id: str, threshold: float = DEFAULT_THRESHOLD,
          limit: int = 60) -> dict:
    """对比两版，返回可直接渲染的结构。"""
    old_meta, new_meta = document_meta(old_id), document_meta(new_id)
    if not old_meta or not new_meta:
        raise ValueError('文献不存在。')
    left, right = load_units(old_id), load_units(new_id)
    if not left or not right:
        raise ValueError('这两篇文献还没有结构化块，无法对比。')

    changes, same, renumbered = diff(left, right, threshold)
    base = max(1, min(len(left), len(right)))
    counts = {'added': 0, 'removed': 0, 'changed': 0}
    for item in changes:
        counts[item['type']] += 1
    chunks = group(changes)
    overlap = body_overlap(left, right)
    warnings = []
    if norm(old_meta['title']) != norm(new_meta['title']):
        # 两篇不是同一篇论文时，逐句对比的结果是"全篇改写"，数字看着吓人但毫无意义。
        warnings.append('两篇标题不同，可能不是同一篇论文的不同版本，对比结果仅供参考。')
    if overlap is not None and overlap < 0.2:
        warnings.append(f'两篇正文只有 {round(overlap * 100)}% 的句子相同，'
                        '可能不是同一篇论文的不同版本，建议核对后再引用对比结论。')

    shown = []
    for chunk in chunks[:limit]:
        items = []
        for item in chunk['items']:
            view = {'type': item['type'], 'score': item['score'],
                    'old': _unit_view(item['old']), 'new': _unit_view(item['new'])}
            if item['type'] == 'changed':
                view['diff'] = word_segments(item['old']['text'], item['new']['text'])
            items.append(view)
        shown.append({
            'type': chunk['type'],
            'section': chunk['section'] or '',
            'page_old': min((item['old']['page'] for item in chunk['items'] if item['old']),
                            default=None),
            'page_new': min((item['new']['page'] for item in chunk['items'] if item['new']),
                            default=None),
            'items': items,
        })

    return {
        'old': old_meta, 'new': new_meta,
        'stats': {
            'old_units': len(left), 'new_units': len(right), 'unchanged': same,
            'renumbered': renumbered, 'substantive': len(changes),
            'added': counts['added'], 'removed': counts['removed'], 'changed': counts['changed'],
            'same_ratio': round(same / base, 3), 'chunks': len(chunks),
            'body_overlap': overlap,
            'truncated': max(0, len(chunks) - len(shown)),
            'threshold': threshold,
        },
        'sections': sections(changes)[:12],
        'chunks': shown,
        'warnings': warnings,
        'reading': 'key 相同 norm 不同判为"仅引用编号变化"，不计入实质修订。',
    }


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - 调试入口
    import sys
    argv = argv or sys.argv[1:]
    if len(argv) < 2:
        print(json.dumps({'usage': 'python -m app.version_diff <旧版id> <新版id>'}, ensure_ascii=False))
        return
    payload = build(argv[0], argv[1])
    print(json.dumps({'stats': payload['stats'], 'sections': payload['sections'][:6]},
                     ensure_ascii=False, indent=1))


if __name__ == '__main__':  # pragma: no cover
    main()

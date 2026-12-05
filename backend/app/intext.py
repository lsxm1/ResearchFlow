# -*- coding: utf-8 -*-
"""正文引用 ↔ 参考文献条目，双向无损跳转的索引。

官方原话里有「文献内文引用**一键无损跳转**」。"无损"这两个字是重点：跳到那一页
不算数，要跳到**那一条**——第 12 页上并排二十条文献，落在页首等于让人自己找。

数据其实早就有：结构层已经在每个正文块上存了 ``ref_markers``（这个块引用了
[3, 11, 12]），在参考文献块上存了 ``ref_target``。但只有两个缺口：

1. **一条参考文献不一定是"一个块"**。PDF 里"REFERENCES"标题之后的整段常常被切成
   一个大块，[1]…[40] 全挤在同一个 ``text`` 里，``ref_target`` 只等于 1。所以这里
   必须按 ``[n]`` 重新切分，不能直接信任块粒度。
2. **反查没人算**。知道"[12] 在第 3 页被引用"需要把 markers 聚起来。

于是这个模块只做三件事：切条目、聚反查、把对不上的地方如实报出来
（正文引用了库里没有的编号 = 解析漏了；有条目却从没被引用 = 可疑）。

**对不上不藏。** ``unresolved`` 与 ``orphan`` 都返回，界面会显示。一个"每条都能跳"
的界面如果其实是靠猜编号凑出来的，比明说"有 3 处对不上"更糟。
"""
import json
import re

from .db import connect

# [12] / [3, 5] / [7–9] / [11-13]。破折号与连字符都要认，PDF 里两种都会出现。
# 注意括号内是"一串逗号分隔的编号，可选再接一个区间"：把 [1, 3] 当区间展开成 1..3
# 会把第 2 条凭空算成被引用过（实测踩到），所以列举与区间必须分开解析。
CITE = re.compile(r'\[(\d{1,3}(?:\s*[,，]\s*\d{1,3})*)(?:\s*[–—−-]\s*(\d{1,3}))?\]')
ENTRY_START = re.compile(r'\[(\d{1,3})\]')
MAX_RANGE = 30
# 一篇论文的参考文献很少超过两百条，正文里的 [256] 八成是表格尺寸或序列长度，
# 当成引用去查条目只会制造"对不上"的噪音。
MAX_NUMBER = 200


def _numbers(text):
    """一段文字里引用到的编号（列举取全部，区间展开）。"""
    found = set()
    for match in CITE.finditer(text or ''):
        listed = [int(number) for number in re.findall(r'\d{1,3}', match[1])]
        found.update(listed)
        if match[2] and listed:
            first, last = listed[-1], int(match[2])
            if first <= last <= first + MAX_RANGE:
                found.update(range(first, last + 1))
    return found


def _split_entries(block):
    """把一个参考文献块按 [n] 切成条目。没有编号的（作者年份制）不切。"""
    text = block['text'] or ''
    starts = list(ENTRY_START.finditer(text))
    if not starts:
        return []
    entries = []
    for position, match in enumerate(starts):
        stop = starts[position + 1].start() if position + 1 < len(starts) else len(text)
        body = re.sub(r'\s+', ' ', text[match.start():stop]).strip()
        if len(body) < 8:
            continue
        entries.append({'number': int(match[1]), 'page': block['page'], 'block_id': block['id'],
                        'seq': block['seq'], 'text': body})
    return entries


def _load(doc_id):
    with connect() as con:
        rows = con.execute(
            'SELECT id,page,seq,kind,text,ref_markers,ref_target,section FROM blocks '
            'WHERE document_id=? ORDER BY page,seq', (doc_id,)).fetchall()
    return rows


def index(doc_id):
    """整篇的引用索引：条目表 + 反查表 + 对不上的地方。"""
    rows = _load(doc_id)
    entries, markers = [], []
    for row in rows:
        if (row['kind'] or '') == 'reference':
            entries.extend(_split_entries(row))
            continue
        try:
            stored = {int(number) for number in json.loads(row['ref_markers'] or '[]')}
        except (TypeError, ValueError):
            stored = set()
        # 块上存的是结构层抽好的，但更稳的是自己再扫一遍：老库可能没填这列。
        numbers = sorted((stored | _numbers(row['text'] or '')))
        numbers = [number for number in numbers if 0 < number <= MAX_NUMBER]
        if numbers:
            snippet = re.sub(r'\s+', ' ', row['text'] or '')
            markers.append({'block_id': row['id'], 'page': row['page'], 'seq': row['seq'],
                            'numbers': numbers, 'snippet': snippet[:180]})

    by_number = {}
    for entry in entries:
        # 同一编号出现两次（分页把 [12] 的正文割开了）时保留更长的那个。
        current = by_number.get(entry['number'])
        if current is None or len(entry['text']) > len(current['text']):
            by_number[entry['number']] = entry

    backrefs = {}
    for marker in markers:
        for number in marker['numbers']:
            backrefs.setdefault(number, []).append(marker)

    for number, entry in by_number.items():
        hits = backrefs.get(number, [])
        entry['cited'] = len(hits)
        entry['first_citation'] = ({'block_id': hits[0]['block_id'], 'page': hits[0]['page']}
                                   if hits else None)

    cited_but_missing = sorted(number for number in backrefs if number not in by_number)
    never_cited = sorted(number for number, entry in by_number.items() if not entry['cited'])
    return {
        'entries': [by_number[number] for number in sorted(by_number)],
        'markers': markers,
        'backrefs': {str(number): hits for number, hits in sorted(backrefs.items())},
        'stats': {'entries': len(by_number), 'markers': len(markers),
                  'citations': sum(len(hits) for hits in backrefs.values()),
                  'unresolved': cited_but_missing, 'orphan': never_cited},
        'note': _note(cited_but_missing, never_cited, by_number, markers),
    }


def _note(unresolved, orphan, by_number, markers):
    # 没有编号条目时（作者–年份制），正文里的 [5] / [256] 是别的含义（公式号、表号），
    # 把它们当"对不上的引用"报出来只会误导，所以这一支直接返回，不列 unresolved。
    if not by_number:
        return ('没有解析出编号式参考文献（这篇是作者–年份制引用），'
                '因此不做内文跳转——把 [n] 猜成某一条文献，比不跳更糟。')
    parts = []
    if unresolved:
        shown = '、'.join(f'[{n}]' for n in unresolved[:8])
        parts.append(f'正文引用了 {len(unresolved)} 个库里没有对应条目的编号（{shown}'
                     f'{"…" if len(unresolved) > 8 else ""}），这些点不会做成可跳转，'
                     f'而不是随便跳到页码相近的一条。')
    if orphan:
        parts.append(f'有 {len(orphan)} 条参考文献从未被正文引用，可能是解析时把编号读错，'
                     f'也可能是它只出现在被裁掉的附录里。')
    if by_number and not unresolved and not orphan and markers:
        parts.append('正文每个引用编号都能对上一条参考文献，且每条都被引用过。')
    return ' '.join(parts)


def page_blocks(doc_id, page):
    """某一页的块，供"结构阅读"视图渲染。参考文献块也会带上编号条目。"""
    with connect() as con:
        rows = con.execute(
            'SELECT id,page,seq,kind,text,section,level,ref_markers FROM blocks '
            'WHERE document_id=? AND page=? ORDER BY seq', (doc_id, page)).fetchall()
    blocks = [{'id': row['id'], 'page': row['page'], 'seq': row['seq'],
               'kind': row['kind'] or 'paragraph', 'text': row['text'] or '',
               'section': row['section'], 'level': row['level']} for row in rows]
    return blocks

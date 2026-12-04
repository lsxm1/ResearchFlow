"""版本差异诊断：给定同一论文的两版 PDF，输出段落级对齐结果。

用法：
    python scripts/probe_version_diff.py <旧版.pdf> <新版.pdf>

只做算法验证，不写库。效果确认后再抽成 backend/app/version_diff.py。

为什么按「句子」而不是按「块」对齐（实测结论）：
v1 切出 102 块、v7 切出 113 块，同一段落两版块边界不同（v1 把 "3.1 Encoder
and Decoder Stacks" 与小节正文并成一块，v7 分成两块）。按块序列对齐时块数一错位，
整段就被判成「删除 + 新增」。块级一致率只有 0.45，句子级能到 0.9 以上。
"""
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
import pymupdf  # noqa: E402
from app import structure  # noqa: E402

SKIP_KIND = {'footer'}
# 标题/图注/公式不切句：它们本身就是最小语义单元，切开反而制造假变化
ATOMIC_KIND = {'title', 'heading', 'caption', 'formula', 'table', 'figure', 'reference'}

HYPHEN = re.compile(r'[\u2010-\u2015\u2212]')
# 排版连字：arXiv v1 用 U+FB01(ﬁ) 等单字形，v7 用普通 f+i。
# 不归一会被当成"整句改写"，实测在 v1/v7 上制造了大批假变化。
LIGATURES = {'\ufb00': 'ff', '\ufb01': 'fi', '\ufb02': 'fl', '\ufb03': 'ffi',
             '\ufb04': 'ffl', '\ufb05': 'st', '\ufb06': 'st'}
# 句末标点 + 空白 + 大写/数字/左括号开头，才认为换句（避开 "Fig. 3" "e.g. x"）
SENT_SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(\[])')
MIN_SENT = 15
# 引用编号：[12] [5, 2, 31] [16–18]。v1→v7 参考文献表变动会让编号整体偏移，
# 不归一的话「[12] 变 [13]」会把整句判成改写，淹没真正的内容修订。
CITATION = re.compile(r'\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]')


def norm(text: str) -> str:
    """归一化：只留小写字母、数字、汉字。

    PDF 换行会在词中插空格，连字符在不同版本可能是 U+2010/连字符/减号，
    标点和空白一律去掉后比较，否则同一个句子会被判成"改过"。
    """
    text = ''.join(LIGATURES.get(ch, ch) for ch in (text or '').lower())
    text = HYPHEN.sub('-', text)
    # 行末断词："transduc- tion" 是同一个词被折行拆开，两版折行位置不同。
    # 去掉"连字符+空白"再统一抹掉所有连字符，否则同一个词会被判成改过。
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


def merge_flow(blocks):
    """把被块边界切断的句子接回去。

    实测 v1 有一句在 "…and conditional" 处被截断，v7 是完整一句
    （到 "…in case of the latter"）。按块切句时，两个半句各自成单元，
    对齐永远配不上，只能判成「删一句 + 加一句」。
    只在同页、同节、同栏、且前块末尾没有句末标点时拼接，避免把左栏末尾
    接到右栏开头。
    """
    merged = []
    for block in blocks:
        prev = merged[-1] if merged else None
        if prev and can_join(prev, block):
            prev = dict(prev)
            prev['text'] = prev['text'].rstrip() + ' ' + block['text'].lstrip()
            merged[-1] = prev
            continue
        merged.append(dict(block))
    return merged


def can_join(prev, cur):
    if prev['kind'] in ATOMIC_KIND or cur['kind'] in ATOMIC_KIND:
        return False
    if prev['page'] != cur['page'] or prev['column'] != cur['column']:
        return False
    if prev['section'] != cur['section']:
        return False
    tail = (prev['text'] or '').rstrip()
    head = (cur['text'] or '').lstrip()
    if not tail or not head or tail[-1] in '.!?:':
        return False
    return head[0].islower() or head[0] in ',(;'


def load(path: str):
    """读出「句子级单元」序列，每个单元记住它来自哪页、哪节、哪块。"""
    with pymupdf.open(path) as doc:
        blocks, _ = structure.build_document_blocks(doc)
    blocks = [b for b in blocks if b['kind'] not in SKIP_KIND and (b.get('text') or '').strip()]
    units = []
    for block in merge_flow(blocks):
        text = block.get('text') or ''
        if block['kind'] in ATOMIC_KIND:
            parts = [text]
        else:
            parts = [p for p in SENT_SPLIT.split(text) if len(p.strip()) >= MIN_SENT]
            if not parts:
                parts = [text]
        for part in parts:
            key = norm(part)
            if not key:
                continue
            units.append({'page': block['page'], 'seq': block['seq'], 'kind': block['kind'],
                          'section': block.get('section') or '', 'text': part.strip(),
                          'norm': key, 'key': key_of(part)})
    return units


def ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def pair_region(olds, news, threshold=0.60):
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
    used_old, used_new, matched = set(), set(), []
    for score, i, j in pairs:
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        matched.append((i, j, score))
    removed = [olds[i] for i in range(len(olds)) if i not in used_old]
    added = [news[j] for j in range(len(news)) if j not in used_new]
    return matched, removed, added


def diff(left, right, threshold=0.60):
    """用 key（引用归一）对齐，再用 norm 区分「内容改了」和「只改了编号」。"""
    matcher = difflib.SequenceMatcher(a=[u['key'] for u in left],
                                      b=[u['key'] for u in right], autojunk=False)
    changes = []
    same = 0
    renumbered = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            same += i2 - i1
            # key 相同但 norm 不同：句中引用编号变了，内容没动
            renumbered += sum(1 for i in range(i2 - i1)
                              if left[i1 + i]['norm'] != right[j1 + i]['norm'])
            continue
        if tag == 'delete':
            changes += [{'type': 'removed', 'old': u, 'new': None, 'score': 0}
                        for u in left[i1:i2]]
            continue
        if tag == 'insert':
            changes += [{'type': 'added', 'old': None, 'new': u, 'score': 0}
                        for u in right[j1:j2]]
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
            changes.append({'type': 'changed', 'old': old, 'new': new, 'score': score})
        changes += [{'type': 'removed', 'old': u, 'new': None, 'score': 0} for u in removed]
        changes += [{'type': 'added', 'old': None, 'new': u, 'score': 0} for u in added]
    return changes, same, renumbered


def group(changes):
    """把连续的同类变化并成片段，避免一句一条刷屏。"""
    out = []
    for item in changes:
        unit = item['new'] or item['old']
        if out and out[-1]['type'] == item['type'] and \
                out[-1]['section'] == unit['section']:
            out[-1]['items'].append(item)
        else:
            out.append({'type': item['type'], 'section': unit['section'],
                        'page': unit['page'], 'items': [item]})
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    left, right = load(sys.argv[1]), load(sys.argv[2])
    changes, same, renumbered = diff(left, right)
    counts = {'added': 0, 'removed': 0, 'changed': 0}
    for item in changes:
        counts[item['type']] += 1
    base = max(1, min(len(left), len(right)))
    print(f'旧版句子 {len(left)}｜新版句子 {len(right)}｜未变 {same}（其中仅引用编号变化 '
          f'{renumbered}）｜新增 {counts["added"]}｜删除 {counts["removed"]}｜改写 {counts["changed"]}')
    print(f'句子级一致率 {same / base:.3f}｜实质修订 {len(changes)} 句｜变化片段 '
          f'{len(group(changes))} 个')
    print('-' * 78)
    for chunk in group(changes)[:20]:
        mark = {'added': '新增', 'removed': '删除', 'changed': '改写'}[chunk['type']]
        print(f'[{mark}] 第 {chunk["page"]} 页 §{chunk["section"]}（{len(chunk["items"])} 句）')
        for item in chunk['items'][:4]:
            if item['type'] == 'changed':
                print(f'  旧: {item["old"]["text"][:130]}')
                print(f'  新: {item["new"]["text"][:130]}')
            else:
                unit = item['new'] or item['old']
                print(f'  {unit["text"][:130]}')
        print()


if __name__ == '__main__':
    main()

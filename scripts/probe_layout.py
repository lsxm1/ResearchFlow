"""诊断脚本：量化当前解析丢掉的版面信息。

用法：
    .venv/Scripts/python.exe scripts/probe_layout.py pdf/1706.03762v7.pdf

输出四组数字，对应评分表里"文档解析 7% / RAG 溯源 8% / 交互 7%"三处的痛点：
1. 栏序错误率  —— 按 y 坐标排序会把左右栏交错，读起来句子是断的
2. 标题树       —— 当前能否识别出一/二/三级标题
3. 公式         —— 有多少文本块其实是公式碎片
4. 引用标记     —— [11] 这类标记有多少，References 条目有多少，能否对齐
"""
import re
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'backend'))
from app.documents import words  # noqa: E402

CITATION = re.compile(r'\[(\d{1,3})(?:\s*[,–-]\s*\d{1,3})*\]')
SECTION = re.compile(r'^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][^\n]{2,80})$')


def column_split(passes):
    """按 x 坐标切左右栏（双栏论文的 page.rect 中线即可粗分）。"""
    return passes


def stat_page(page):
    """返回：blocks 数、按 y 排序时的跨栏交错次数、按栏排序时的交错次数。"""
    drawer = page.get_text('dict', flags=pymupdf.TEXTFLAGS_TEXT)
    blocks = [b for b in drawer['blocks'] if b.get('type') == 0 and b['bbox'][3] - b['bbox'][1] > 2]
    if not blocks:
        return None
    page_w = page.rect.width
    mid = page_w / 2
    # 段落即使印在左栏，右边界也常常越过中线，所以用"左边界"判栏更可靠。
    # 跨栏（通栏）块靠宽度识别：超过页宽 65% 视为跨栏。
    def column(b):
        x0, _, x1, _ = b['bbox']
        if x1 - x0 > page_w * 0.65:
            return -1
        return 0 if x0 < mid else 1

    by_y = sorted(blocks, key=lambda b: (round(b['bbox'][1], 1), b['bbox'][0]))
    by_col = sorted(blocks, key=lambda b: (column(b) if column(b) >= 0 else 0, b['bbox'][1], b['bbox'][0]))

    def disorder(order):
        """统计"相邻两块栏号来回跳"的次数：来回跳 = 读者读到断句。"""
        cols = [column(b) for b in order if column(b) >= 0]
        return sum(1 for a, b in pairwise(cols) if a != b)

    return {
        'blocks': len(blocks),
        'wide': sum(1 for b in blocks if column(b) == -1),
        'y_disorder': disorder(by_y),
        'col_disorder': disorder(by_col),
        'lines': sum(len(b['lines']) for b in blocks),
    }


def heading_stats(pdf):
    """用字号聚类找标题：正文正文字号取众数，大于正文且加粗的当作标题候选。"""
    sizes = Counter()
    candidates = []
    for page in pdf:
        drawer = page.get_text('dict', flags=pymupdf.TEXTFLAGS_TEXT)
        for block in drawer['blocks']:
            if block.get('type') != 0:
                continue
            for line in block['lines']:
                spans = line['spans']
                if not spans:
                    continue
                text = ''.join(s['text'] for s in spans).strip()
                if len(words(text)) < 2:
                    continue
                size = round(max(s['size'] for s in spans), 1)
                sizes[size] += len(words(text))
                if text and SECTION.match(text):
                    candidates.append((size, len(line['spans']), text[:70]))
    body = sizes.most_common(1)[0][0] if sizes else 0
    bigger = [c for c in candidates if c[0] > body + 0.5]
    return body, len(candidates), bigger


def formula_stats(pdf):
    """公式碎片：字体名含 Math/Symbol/CMMI，或字符里数学符号密度的块。"""
    math_font = re.compile(r'(CMMI|CMSY|CMEX|Symbol|STIX|Math|MTExtra)', re.I)
    total = math_blocks = 0
    for page in pdf:
        for block in page.get_text('dict')['blocks']:
            if block.get('type') != 0:
                continue
            total += 1
            fonts = {s['font'] for line in block['lines'] for s in line['spans']}
            if any(math_font.search(f) for f in fonts):
                math_blocks += 1
    return total, math_blocks


def citation_stats(pdf):
    text = '\n'.join(page.get_text() for page in pdf)
    marks = CITATION.findall(text)
    ref_heading = re.search(r'^\s*(?:\d+[.\s]+)?references\s*$', text, re.I | re.M)
    tail = text[ref_heading.end():] if ref_heading else ''
    entries = re.findall(r'^\s*\[(\d{1,3})\]', tail, re.M)
    return len(marks), len(entries), bool(ref_heading)


def main(path):
    pdf = pymupdf.open(path)
    print(f'文件：{path}')
    print(f'页数：{len(pdf)}')
    print()

    print('--- 1. 栏序 ---')
    totals = Counter()
    for page in pdf[:12]:
        row = stat_page(page)
        if row:
            for k, v in row.items():
                totals[k] += v
    print(f'  抽样前 12 页，共 {totals["blocks"]} 个文本块，其中跨栏块 {totals["wide"]} 个')
    print(f'  按 y 坐标排序时的跨栏来回跳：{totals["y_disorder"]} 次（= 当前实现）')
    print(f'  按栏优先排序时的跨栏来回跳：{totals["col_disorder"]} 次（= 改造后）')
    print()

    print('--- 2. 标题 ---')
    body, cand, big = heading_stats(pdf)
    print(f'  正文字号：{body}pt')
    print(f'  形如编号标题的行：{cand} 条，其中字号大于正文：{len(big)} 条')
    for size, _, text in big[:6]:
        print(f'    {size}pt  {text}')
    print()

    print('--- 3. 公式 ---')
    total, math_blocks = formula_stats(pdf)
    print(f'  文本块 {total} 个，含数学字体的块 {math_blocks} 个（{math_blocks/max(total,1):.1%}）')
    print()

    print('--- 4. 引用 ---')
    marks, entries, has_heading = citation_stats(pdf)
    print(f'  正文引用标记 [n] 出现 {marks} 次')
    print(f'  参考文献区：{"找到" if has_heading else "未找到"}，条目 {entries} 条')
    print(f'  → 当前双向跳转只能按页跳，无法按条目对齐 {entries} 条参考文献')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'pdf/1706.03762v7.pdf')

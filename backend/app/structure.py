"""版面结构重建：把「一页一团文本」变成有类型、有序、可定位的块序列。

v1 的做法是 `page.get_text('blocks')` 直接拼字符串，丢掉了栏号、层级、公式和引用。
本模块只做一件事：给每页产出契约里的 Block 列表，且**按阅读顺序**排好。

设计取舍（答辩会被问，写在这里）：
1. 不引入 MinerU/Marker 作为必需依赖。它们准确率更高，但要下载 1GB+ 权重、要求 GPU，
   评审环境不一定能跑。这里用 PyMuPDF 的原生信息（字号、字体名、坐标、绘图对象）做启发式，
   在 arXiv 双栏论文上可以达到可用精度；MinerU 作为可选增强，见 `structure_mineru.py`（待接）。
2. 栏序用「左边界聚类」而非「中线切分」：双栏论文的段落右边界常常越过中线，
   用中线切会把左栏段落判成通栏。这里对窄块取左边界、对宽块判通栏。
3. 标题层级不靠字号绝对值（Attention 论文的正文字号是 10.0/10.1/9.9 三档，只差 0.1pt），
   而靠「编号正则 + 加粗 + 相对字号」三者投票。
"""
import re
from collections import Counter
from statistics import median

import pymupdf

KIND_TITLE = 'title'
KIND_HEADING = 'heading'
KIND_PARA = 'paragraph'
KIND_FORMULA = 'formula'
KIND_TABLE = 'table'
KIND_FIGURE = 'figure'
KIND_CAPTION = 'caption'
KIND_REFERENCE = 'reference'
KIND_LIST = 'list'
KIND_FOOTER = 'footer'

# 数学字体：CMMI/CMSY 是 LaTeX 默认数学字体，STIX/Math 是 Word/新版 TeX 常用
MATH_FONT = re.compile(r'(CMMI|CMSY|CMEX|MSBM|Math|MTExtra|Euclid)', re.I)
# 只有数学字体占了一半以上字符才算公式块。作者名后的星号上标也用 CMSY，
# 若按"含数学字体"判定，整页作者列表都会被误判成公式。
EUROSTILE = re.compile(r'^(E[A-Z]{2}\d{3}|SFTT\d{4})', re.I)
CITATION = re.compile(r'\[(\d{1,3})(?:\s*[,–—-]\s*(\d{1,3}))*\]')
REF_ENTRY = re.compile(r'^\s*\[(\d{1,3})\]')
# 章节标题：1 / 1.2 / 3.2.1 开头，后接标题文字；也接受无编号的常见一级标题
SECTION_NUMBERED = re.compile(r'^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+(\S.{1,90})$')
# 编号单独成行的情形："3.1" / "3.2.1"
NUMBER_ONLY = re.compile(r'^\s*\d{1,2}(?:\.\d{1,2}){1,2}\s*$')
# 允许"3.1 Scaled Dot-Product Attention"这种编号与标题同行，也允许只有编号
SECTION_HEAD = re.compile(r'^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s*(.*)$')
SECTION_PLAIN = re.compile(r'^\s*(abstract|introduction|related work|conclusion|references|'
                           r'acknowledg(?:e)?ments?|appendix)\b', re.I)
CAPTION = re.compile(r'^\s*(figure|fig\.|table)\s*\d+', re.I)
# arXiv 侧边水印，如 "arXiv:1706.03762v7  [cs.CL]  2 Aug 2023"
ARXIV_STAMP = re.compile(r'arxiv\s*:\s*\d{4}\.\d{4,5}', re.I)
# 参考文献区的起始标题
REF_HEADING = re.compile(r'^\s*(?:\d+[.\s]+)?(references|bibliography|参考文献)\s*$', re.I)
# 附录标题："Appendix A" / "A Additional Details" / "A.1 ..."
APPENDIX_HEADING = re.compile(r'^\s*(?:appendix\s+)?([A-Z](?:\.\d{1,2}){0,2})\.?\s+\S.{2,80}$')
APPENDIX_WORD = re.compile(r'^\s*appendix\b', re.I)


def _line_text(line):
    return ''.join(span['text'] for span in line['spans'])


def _line_size(line):
    sizes = [span['size'] for span in line['spans'] if span['text'].strip()]
    return max(sizes) if sizes else 0.0


def _line_bold(line):
    for span in line['spans']:
        name = span['font'].lower()
        if 'bold' in name or 'black' in name or 'semibold' in name:
            return True
    return False


def body_size(doc, pages=(0, 1, 2)):
    """正文基准字号：取抽样页里字符数最多的字号。"""
    counter = Counter()
    for index in pages:
        if index >= len(doc):
            break
        for block in doc[index].get_text('dict', flags=pymupdf.TEXTFLAGS_TEXT)['blocks']:
            if block.get('type') != 0:
                continue
            for line in block['lines']:
                size = round(_line_size(line), 1)
                counter[size] += len(_line_text(line).strip())
    return counter.most_common(1)[0][0] if counter else 10.0


def column_edges(lines, page_width):
    """从行左边界里找出双栏的两个起始 x。

    双栏论文的行左边界只有两个簇（左栏起点、右栏起点），所以对左边界做
    一维 2-means 即可；不依赖行宽，因为段落行经常紧贴另一栏。
    返回 (left_x, right_x) 或 None（单栏）。
    """
    lefts = sorted(item['bbox'][0] for item in lines)
    if len(lefts) < 6:
        return None
    mid = page_width / 2
    low = [x for x in lefts if x < mid]
    high = [x for x in lefts if x >= mid]
    # 双栏要求两侧都有实质量的块，且右栏起点明确越过中线
    if len(low) < len(lefts) * .25 or len(high) < len(lefts) * .25:
        return None
    if median(high) - median(low) < page_width * .3:
        return None
    # 对两簇各取中位数作为栏起点，再做一次细化
    left_x = median(low) if low else lefts[0]
    right_x = median(high) if high else lefts[-1]
    for _ in range(4):
        near_left = [x for x in lefts if abs(x - left_x) < abs(x - right_x)]
        near_right = [x for x in lefts if abs(x - left_x) >= abs(x - right_x)]
        if not near_left or not near_right:
            return None
        left_x, right_x = median(near_left), median(near_right)
    return left_x, right_x


def is_two_column(lines, page_width):
    return column_edges(lines, page_width) is not None


def page_lines(page):
    """展平成块，保留每块的 bbox/字号/加粗/字体。

    注意：PyMuPDF 的 `lines` 是段落内的逻辑行，左边界全部相同（实测 Attention 论文
    53 行里有 49 行左边界都是 108）。用它做栏识别必然失败，所以这里以**块**为单位。
    """
    out = []
    for block in page.get_text('dict', flags=pymupdf.TEXTFLAGS_TEXT)['blocks']:
        if block.get('type') != 0:
            continue
        spans = [span for line in block['lines'] for span in line['spans'] if span['text'].strip()]
        if not spans:
            continue
        text = ' '.join(''.join(s['text'] for s in line['spans']).strip() for line in block['lines']).strip()
        if not text:
            continue
        fonts = {span['font'] for span in spans}
        math_chars = sum(len(span['text'].strip()) for span in spans if MATH_FONT.search(span['font']))
        total = max(len(text), 1)
        sizes = [span['size'] for span in spans]
        out.append({
            'bbox': list(block['bbox']),
            'text': text,
            'size': max(sizes),
            'bold': _block_bold(span_fonts=fonts),
            'math': math_chars / total >= .5,
            'fonts': fonts,
            'alignment': block.get('align', 0),
            'block_no': block.get('number', 0),
        })
    return out


def _block_bold(span_fonts):
    return any(('bold' in f.lower() or 'black' in f.lower() or 'medi' in f.lower()
                or 'semibold' in f.lower()) for f in span_fonts)


def assign_columns(lines, page_width):
    """给每行标栏号，并返回按阅读顺序排好的列表。"""
    edges = column_edges(lines, page_width)
    left_x, right_x = edges if edges else (0, page_width)
    for line in lines:
        if not edges:
            line['column'] = -1
            continue
        x0, _, x1, _ = line['bbox']
        # 起点落在右栏起点附近 -> 右栏；否则左栏。
        # 通栏（标题、跨栏图）起点在左栏但右边界明显超过右栏起点 + 栏宽的一半。
        if abs(x0 - right_x) < abs(x0 - left_x) and x0 > left_x + page_width * .1:
            line['column'] = 1
        elif x1 > right_x + (page_width - right_x) * .85:
            line['column'] = -1
        else:
            line['column'] = 0
    if not edges:
        return sorted(lines, key=lambda l: (round(l['bbox'][1], 1), l['bbox'][0]))
    return _order_two_column(lines, page_width)


def _order_two_column(lines, page_width):
    """通栏块（标题、跨栏图、摘要）作为切分点：它之前的左右栏先读完，再读它。"""
    bands = []
    current = {0: [], 1: []}
    for line in sorted(lines, key=lambda l: (round(l['bbox'][1], 1), l['bbox'][0])):
        if line['column'] == -1:
            bands.append((current, line))
            current = {0: [], 1: []}
        else:
            current[line['column']].append(line)
    bands.append((current, None))

    ordered = []
    for columns, wide in bands:
        ordered.extend(sorted(columns[0], key=lambda l: l['bbox'][1]))
        ordered.extend(sorted(columns[1], key=lambda l: l['bbox'][1]))
        if wide is not None:
            ordered.append(wide)
    return ordered


def merge_lines(lines, base_size):
    """把行合并成块：同栏、同字号、同粗体、行距接近的连续行归为一块。"""
    blocks = []
    for index, line in enumerate(lines):
        stripped = line['text'].strip()
        # 编号单独成行（"3.1" 一行、"Scaled Dot-Product Attention" 下一行）是论文排版常态，
        # 必须合并，否则二级标题会全部丢失。
        if NUMBER_ONLY.match(stripped) and index + 1 < len(lines):
            following = lines[index + 1]
            if (following['column'] == line['column']
                    and following['bbox'][1] - line['bbox'][3] < line['size'] * 2.2
                    and len(following['text'].strip()) < 90
                    and (following['bold'] or following['size'] >= line['size'] - .2)):
                line = {**line, 'text': f'{stripped} {following["text"].strip()}',
                        'bbox': [line['bbox'][0], line['bbox'][1],
                                 max(line['bbox'][2], following['bbox'][2]),
                                 max(line['bbox'][3], following['bbox'][3])]}
                lines[index + 1] = {**following, 'text': '', 'skip': True}
        if line.get('skip') or not line['text'].strip():
            continue
        last = blocks[-1] if blocks else None
        same = (
            last is not None
            and last['column'] == line['column']
            and abs(last['size'] - line['size']) < .25
            and last['bold'] == line['bold']
            and last['math'] == line['math']
            and line['bbox'][1] - last['bbox'][3] < line['size'] * 1.1
            and not SECTION_NUMBERED.match(line['text'].strip())
            and not CAPTION.match(line['text'].strip())
        )
        if same:
            last['lines'].append(line)
            last['bbox'][2] = max(last['bbox'][2], line['bbox'][2])
            last['bbox'][3] = max(last['bbox'][3], line['bbox'][3])
            last['text'] += (' ' if not last['text'].endswith('-') else '') + line['text'].strip()
        else:
            blocks.append({'lines': [line], 'bbox': list(line['bbox']), 'text': line['text'].strip(),
                           'size': line['size'], 'bold': line['bold'], 'math': line['math'],
                           'column': line['column']})
    return blocks


def _heading_beats_references(block, base_size, in_references):
    """在参考文献区里，附录标题必须"版式上像标题"才成立。

    实测（BERT）：参考文献条目以作者缩写开头——"Z. Chen, H. Zhang, ... 2018."——
    正好命中 APPENDIX_HEADING（"Z." + 空格 + 内容）。一旦被判成附录，
    reference_started 被置回 False，后面整段参考文献就成了正文，
    参考文献只剩前 9 条（字母 A、B 开头的），C 之后全部丢失。

    版式判据比文本正则更可靠：附录标题必然更大或加粗，而文献条目与正文同字号。
    """
    if not in_references:
        return True
    return block['bold'] or block['size'] > base_size + .15


def classify(block, base_size, in_references, page_height, base_font=None):
    text = block['text']
    stripped = text.strip()
    y0, y1 = block['bbox'][1], block['bbox'][3]
    # 页眉/页脚：位于页面上下 7% 且只有一两行，优先判掉，否则 arXiv 水印会被当成标题
    if (y1 < page_height * .07 or y0 > page_height * .93) and len(stripped) < 160:
        return KIND_FOOTER
    # arXiv 侧边水印：字很大但内容是编号，任何位置都判为页脚
    if ARXIV_STAMP.search(stripped) and len(stripped) < 120:
        return KIND_FOOTER
    if REF_HEADING.match(stripped):
        return KIND_HEADING
    # 参考文献区里只有"[n] ..."形式的条目算 reference；附录标题、图表说明要能跳出来，
    # 否则参考文献之后的全部附录都会被吞掉（实测 BERT 附录 C.1 曾被误判）。
    if REF_ENTRY.match(stripped):
        return KIND_REFERENCE
    if APPENDIX_HEADING.match(stripped):
        # 表格内文本常形如 "C T1 T[SEP]..."，会被附录正则误命中。
        # 真正的附录标题含常见英文词，且不是全大写的记号串。
        if not _looks_like_table_junk(stripped) and _heading_beats_references(block, base_size, in_references):
            return KIND_HEADING
    if in_references and not (CAPTION.match(stripped) or NUMBER_ONLY.match(stripped)):
        # 参考文献区内不带编号的续行仍是条目内容。
        # 但附录标题也会落在这里（实测 Transformer 的 "Attention Visualizations"），
        # 一旦混进 reference，引用核对就会读到一条不是文献的"文献"。
        # 判据用版式事实：标题短、没有年份、没有作者逗号串。
        if APPENDIX_WORD.match(stripped) or (
                len(stripped) <= 60 and not re.search(r'\b(?:19|20)\d{2}\b', stripped) and ',' not in stripped):
            return KIND_HEADING
        return KIND_REFERENCE
    if CAPTION.match(stripped) and len(stripped) < 400:
        return KIND_CAPTION
    if block['math'] and len(stripped) < 300:
        return KIND_FORMULA
    # 标题：编号标题 + 加粗/字号更大，或全大写短行
    numbered = SECTION_NUMBERED.match(stripped) or SECTION_PLAIN.match(stripped)
    if numbered and len(stripped) < 110:
        bigger = block['size'] > base_size + .15
        if block['bold'] or bigger or SECTION_PLAIN.match(stripped):
            return KIND_HEADING
    # 主标题：显著大于正文。用"该页最大字号"相对判断，避免把页眉水印当标题。
    if block['size'] > base_size * 1.35 and len(stripped) < 160:
        # arXiv 水印是 20pt 但内容是编号，不能当标题
        if ARXIV_STAMP.search(stripped) or re.match(r'^\s*\[?cs\.', stripped, re.I):
            return KIND_FOOTER
        return KIND_TITLE
    # 加粗短块：只有带编号或全大写（如 "BERT"）才算标题，否则是作者行/机构行
    if block['size'] > base_size + .3 and block['bold'] and len(stripped) < 160:
        if NUMBER_ONLY.match(stripped) or stripped.isupper():
            return KIND_HEADING
        return KIND_PARA
    if re.match(r'^\s*(?:[-•·*]|\(?\d{1,2}[.)])\s+\S', stripped):
        return KIND_LIST
    return KIND_PARA


def extract_tables(page, blocks, text_lines):
    """用 PyMuPDF 的 find_tables 补上表格；把被表格覆盖的文本块标为 table。"""
    tables = []
    try:
        found = page.find_tables()
    except Exception:  # noqa: BLE001 - 旧版 PyMuPDF 没有该 API 时静默降级
        return tables
    for table in getattr(found, 'tables', []):
        try:
            data = table.extract()
            bbox = list(table.bbox)
        except Exception:  # noqa: BLE001
            continue
        rows = [[(cell or '').strip() for cell in row] for row in data]
        if len(rows) < 2 or len(rows[0]) < 2:
            continue
        html = _table_html(rows)
        tables.append({'bbox': bbox, 'rows': rows, 'html': html})
    return tables


def _table_html(rows):
    head = ''.join(f'<th>{_escape(cell)}</th>' for cell in rows[0])
    body = ''.join('<tr>' + ''.join(f'<td>{_escape(cell)}</td>' for cell in row) + '</tr>' for row in rows[1:])
    return f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _escape(text):
    return (text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))


def _looks_like_table_junk(text):
    """判掉被标题正则误命中的表格/公式残片，如 'C T1 T[SEP] ... TN T1’ ...'。

    注意：'3 BERT'、'4.1 GLUE' 这类含全大写缩写的正常标题不能被判掉，
    所以不用"小写字母比例"做判据，只认结构性符号。
    """
    if '[SEP]' in text or '...' in text:
        return True
    if text.count('[') + text.count(']') + text.count('’') >= 2:
        return True
    # 单引号、数学记号密集，且词数很少
    if (text.count('\u2019') + text.count('\u2018')) >= 1 and len(text.split()) <= 3:
        return True
    return False


def ref_markers(text):
    """抽 [11] 和 [3–5] 这类引用编号。"""
    found = []
    for match in CITATION.finditer(text):
        start = int(match.group(1))
        end = match.group(2)
        if end and re.search(r'[–—-]', match.group(0)):
            for number in range(start, int(end) + 1):
                if number - start < 20:
                    found.append(number)
        else:
            found.append(start)
    return sorted(set(found))


def build_blocks(doc, page_index, base_size, reference_started=False):
    """单页 -> (blocks, reference_started)。blocks 已按阅读顺序排好。"""
    page = doc[page_index]
    lines = page_lines(page)
    if not lines:
        return [], reference_started
    lines = assign_columns(lines, page.rect.width)
    raw_blocks = merge_lines(lines, base_size)
    tables = extract_tables(page, raw_blocks, lines)

    result = []
    seq = 0
    for block in raw_blocks:
        seq += 1
        text = block['text']
        if REF_HEADING.match(text.strip()):
            reference_started = True
        elif (APPENDIX_HEADING.match(text.strip()) and not _looks_like_table_junk(text.strip())
              and _heading_beats_references(block, base_size, reference_started)):
            # 进入附录即退出参考文献区，否则附录全文会被误标成 reference。
            # 同样要求"版式上像标题"：否则作者缩写开头的文献条目会提前关掉参考文献区。
            reference_started = False
        kind = classify(block, base_size, reference_started, page.rect.height)
        # 表格覆盖：把与表格 bbox 高度重叠的块标成 table
        for table in tables:
            overlap = _overlap(block['bbox'], table['bbox'])
            if overlap > .5:
                kind = KIND_TABLE
                text = ''
                block['html'] = table['html']
                break
        item = {
            'page': page_index + 1, 'seq': seq, 'kind': kind, 'text': text or None,
            'html': block.get('html'), 'latex': text if kind == KIND_FORMULA else None,
            'level': None, 'section': None, 'path': [], 'column': block['column'],
            'bbox': [round(v, 1) for v in block['bbox']],
            'font_size': round(block['size'], 1), 'is_bold': block['bold'],
            'ref_markers': ref_markers(text) if text else [],
            'ref_target': int(REF_ENTRY.match(text.strip()).group(1)) if kind == KIND_REFERENCE and REF_ENTRY.match(text.strip()) else None,
        }
        result.append(item)
    return result, reference_started


def _overlap(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1)
    return inter / area


def assign_tree(blocks, state):
    """跨页维持标题栈，给每个块写入 level/section/path。

    state: {'stack': [(level, number, title)], 'title_done': bool}
    """
    stack = state.setdefault('stack', [])

    def current_section():
        return stack[-1][1] if stack else None

    def current_path():
        return [entry[1] for entry in stack]

    for block in blocks:
        text = (block['text'] or '').strip()
        if block['kind'] == KIND_TITLE and not state.get('title_done'):
            block['level'] = 0
            block['path'] = []
            state['title_done'] = True
            continue
        if block['kind'] == KIND_HEADING:
            match = SECTION_NUMBERED.match(text)
            if match:
                number = match.group(1)
                depth = number.count('.') + 1
            else:
                # 附录：A / A.1 / A.1.2 也要有层级，否则 A.1 和 A 会被并列成 L1
                appendix = APPENDIX_HEADING.match(text)
                if appendix and re.match(r'^[A-Z](?:\.\d{1,2}){0,2}$', appendix.group(1)):
                    number = appendix.group(1)
                    depth = number.count('.') + 1
                else:
                    number = re.sub(r'\s+', '-', text.lower())[:24] or 'section'
                    depth = 1
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, number, text[:90]))
            block['level'] = depth
            block['section'] = number
            block['path'] = current_path()
            continue
        block['section'] = current_section()
        block['path'] = current_path()
        if block['kind'] == KIND_REFERENCE and block.get('ref_target') is not None:
            block['section'] = current_section() or 'references'
    return blocks


def page_figures(doc, index):
    """把页面里的嵌入图像变成 figure 块。

    原来的结构只产出 caption（图注），图本体没有块——前端点"图 1"只能看到一行字。
    官方评分细则要求解析「公式、表格、图表」，图注不等于图。
    只收面积够大的嵌入图像，跳过 logo、水印这类小图标（宽 < 60 或高 < 40）。
    """
    try:
        infos = doc[index].get_image_info()
    except Exception:  # noqa: BLE001 - 取不到图像信息不影响其余结构
        return []
    figures = []
    for info in infos:
        rect = info.get('bbox')
        if not rect or len(rect) != 4:
            continue
        x0, y0, x1, y1 = rect
        if (x1 - x0) < 60 or (y1 - y0) < 40:
            continue
        figures.append({
            # build_blocks 的 page 是 1-based，这里必须一致，否则 block_id
            # (doc:page:seq) 会和第 N-1 页的块撞主键——实测 rebuild 直接失败。
            'page': index + 1, 'seq': 0, 'kind': KIND_FIGURE, 'text': '',
            'html': None, 'latex': None, 'level': None, 'section': None,
            'path': [], 'column': -1,
            'bbox': [round(value, 1) for value in rect],
            'font_size': 0.0, 'is_bold': False,
            'ref_markers': [], 'ref_target': None, 'ocr': False,
        })
    return figures


def merge_figures(blocks, figures):
    """按纵坐标把图插进阅读顺序，并重排 seq。

    不插到页末：seq 决定前端和 block_id 的顺序，图排到最后会让"图 1 在第 3 页"
    变成"第 3 页最后一屏"，点图注跳过去是空的。
    重排 seq 是安全的：blocks 与 chunks 由 build_structure 一起重建，不会出现悬空引用。
    """
    for figure in figures:
        position = len(blocks)
        for cursor, block in enumerate(blocks):
            top = (block.get('bbox') or [0, 0, 0, 0])[1]
            if top > figure['bbox'][1]:
                position = cursor
                break
        blocks.insert(position, figure)
    for cursor, block in enumerate(blocks):
        block['seq'] = cursor
    return blocks


def build_document_blocks(doc):
    """整个 PDF -> 按阅读顺序排好的块列表（含跨页标题栈）。"""
    base = body_size(doc)
    state = {'stack': [], 'title_done': False}
    reference_started = False
    all_blocks = []
    for index in range(len(doc)):
        blocks, reference_started = build_blocks(doc, index, base, reference_started)
        figures = page_figures(doc, index)
        if figures:
            blocks = merge_figures(blocks, figures)
        if blocks:
            assign_tree(blocks, state)
        all_blocks.extend(blocks)
    return all_blocks, base

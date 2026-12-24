"""把现有能力包成模型可选的工具。

每个工具三件套：`when`（什么时候该用）、`args`（参数说明）、`run`（执行）。
`when` 是给模型看的，不是给自己看的——它决定了模型会不会在正确的时机选这个工具。

返回值约定：`{'evidence': [...], 'degraded': '可选，失败降级说明'}`
evidence 每条至少含 page / text / section，能定位到原文。
"""
import json
import re

from .compare_plan import FIELDS
from .comparison import find_cells
from .db import connect

# 决策循环里的检索走混合通道（BM25 + LSA，RRF 融合）；
# 对比/写作等规则流程仍用纯 BM25，避免一次改动波及全部出口。
from .retrieval import retrieve_hybrid as retrieve


def _row_to_evidence(row, score=None):
    return {
        'id': row['id'], 'document_id': row['document_id'], 'page': row['page'],
        'text': row['text'], 'section': row['section'], 'kind': row['kind'],
        'block_id': row['block_id'], 'title': row['title'],
        'bbox': json.loads(row['bbox']) if isinstance(row['bbox'], str) else row['bbox'],
        'score': score,
        'file_url': f"/api/documents/{row['document_id']}/file#page={row['page']}",
    }


def _cell_parts(cell):
    """把一格对比结果压成给模型读的短语。

    外部评审抓到的 P0：训练步数/耗时这类复合字段的结果只在 ``excerpts`` 里
    （每项一个子字段 + ``display`` 值 + ``quote`` 原文），顶层 ``quote`` 是空的。
    旧摘要只读 ``cell['quote']``，于是 BERT 明明有 "1,000,000 steps" 却被写成
    "未找到"，模型照着摘要回答"原文未报告"。三层都要读：
    顶层 quote → excerpts 的 display → excerpts 的 quote。
    """
    status = cell.get('status')
    excerpts = [item for item in (cell.get('excerpts') or []) if isinstance(item, dict)]
    parts = []
    for item in excerpts:
        if item.get('status') != 'verified_excerpt':
            if item.get('status') == 'conflict':
                parts.append(f"{item.get('label') or '值'}：存在冲突")
            continue
        value = (item.get('display') or item.get('quote') or '').strip()
        if not value:
            continue
        label = (item.get('label') or '').strip()
        parts.append(f'{label}：{value}' if label else value)
    quote = (cell.get('quote') or '').strip()
    if not parts:
        if status == 'verified_excerpt' and quote:
            parts.append(quote)
        elif status == 'missing':
            parts.append('未找到')
        elif quote:
            parts.append(f'仅候选（{status}）')
        else:
            parts.append('未找到')
    elif quote and status == 'verified_excerpt' and len(parts) == 1:
        # 只有一项且顶层有更短的原句时，给原文短句 + 结构化值，方便模型引用
        parts.append(quote)
    return parts


def _atom_parts(cell, limit=260):
    """给裁判池用的字符串形式：顶层 quote 与 excerpts 的 display/quote 都拼进去。

    归属校验（attribution_conflict）在 pool 上按分句找数字重新绑定变体/指标。
    如果 pool 只有顶层 quote，复合字段（训练步数在 excerpts.display 里、原文句在
    excerpts.quote 里）根本进不了池——数字"不在引用原文中"，正确答案反被拒绝；
    而如果池里不带 display，数字与变体也不在同一分句里，归属对不上。
    """
    atoms = []
    quote = (cell.get('quote') or '').strip()
    if quote:
        atoms.append(quote)
    for item in (cell.get('excerpts') or []):
        if not isinstance(item, dict):
            continue
        for key in ('display', 'quote'):
            value = (item.get(key) or '').strip()
            if value:
                atoms.append(value)
    out = []
    seen = set()
    for atom in atoms:
        if atom[:60] in seen:
            continue
        seen.add(atom[:60])
        out.append(atom[:limit])
    return out


def _clean_ids(value, fallback):
    """模型常把 document_ids 传成 None / '' / [] / 半截字符串，统一按缺省处理。

    实测 DeepSeek 会写 `"document_ids":` 后留空，如果不挡，检索范围会变空、
    只返回零散结果，看起来像"检索能力差"，实际是参数被污染。
    """
    if value is None or value == '':
        return list(fallback)
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return list(fallback)
    ids = [str(v).strip() for v in value if str(v).strip()]
    valid = [v for v in ids if v in fallback] if fallback else ids
    return valid or list(fallback)


def _resolve_doc(value, fallback):
    """把模型传的 document_id 归一；归一不了就返回空，**不再退回第一篇**。

    实测模型会把证据编号（P1）或论文序号（D1）当 document_id 传进来，
    这样每次都会"查不到"，看着像系统坏了，其实是参数域没对齐。所以这里做一层翻译。

    但"翻译不了就退回第一篇"是错的，而且错得很隐蔽：裁判只校验"数字出现在引用段落里"，
    不校验"这段是不是用户问的那篇"，于是拿错论文的答案有机会通过校验——
    抗幻觉的最后一关被这行兜底绕过去了。多篇场景下宁可返回空、让调用方降级提示模型
    重试，也不能静默换一篇作答。

    只有一篇时是例外：兜底到唯一那篇不可能拿错，退回去反而省掉一次无意义的往返。
    """
    text = str(value or '').strip()
    if len(fallback) <= 1:
        return fallback[0] if fallback else ''
    if text in fallback:
        return text
    # D1 / P1 / 1 这类序号，映射到第 n 篇。纯数字也要认——
    # 上面 docstring 一直写着支持，但实现只判了 D/P 前缀，模型传 "2" 时翻译不出来。
    digits = ''.join(ch for ch in text if ch.isdigit())
    looks_ordinal = bool(text) and (text[0].upper() in ('D', 'P') or text.isdigit())
    if digits and looks_ordinal and len(text) <= 3:
        index = int(digits) - 1
        if 0 <= index < len(fallback):
            return fallback[index]
    return ''


def _canonical_field(name: str) -> str:
    """把模型写的字段名映射到 FIELDS 的 key。

    实测模型三种写法都出现过：英文 key（hardware）、中文标签（训练硬件）、
    自然语言（GPU/TPU 型号与数量）。第三种如果直接拒，它会改三次名，
    6 步预算里有一半花在这上面。关键词按"具体度高"排序，避免"训练"这种
    泛词把"训练目标"误判成"训练时长"。
    """
    text = name.strip()
    if text in FIELDS:
        return text
    for key, field in FIELDS.items():
        if text == field.label:
            return key
    lowered = text.lower()
    keywords = (
        ('hardware', ('gpu', 'tpu', '硬件', '显卡', '设备', '芯片')),
        ('schedule', ('步数', 'steps', '时长', '耗时', 'schedule', '小时', 'hours', 'time')),
        ('parameters', ('参数量', '参数', 'parameter', 'model size')),
        ('optimizer', ('优化器', 'optimizer', '学习率', 'learning rate')),
        ('objective', ('训练目标', 'objective', '损失', 'loss')),
        ('data', ('数据集', '训练数据', 'dataset', '语料', 'corpus')),
        ('context', ('上下文', 'context', '序列长度', 'sequence length')),
        ('architecture', ('结构', 'architecture', '层数', 'layers')),
        ('layer_norm', ('归一化', 'norm')),
        ('metrics', ('指标', 'metric', '准确率', 'accuracy', 'glue', 'squad')),
        ('energy', ('能耗', 'energy', '功耗')),
    )
    for key, words in keywords:
        if any(word in lowered for word in words):
            return key
    return text


def catalog() -> list[dict]:
    """工具清单（名称、用途、参数），给界面与答辩展示用。

    刻意从 `make_tools` 里生成而不是另维护一份：两边各写一遍的时候，
    加了工具忘了改清单，界面上就会写着"6 个工具"而实际能调 7 个。
    """
    specs = make_tools([], arxiv_search=lambda *_a, **_k: [], arxiv_fetch=lambda *_a, **_k: None)
    return [{'name': name, 'when': spec['when'], 'args': spec['args']} for name, spec in specs.items()]


def make_tools(document_ids: list[str], arxiv_search=None, arxiv_fetch=None, question: str = ''):
    """构造工具集。document_ids 为空时只保留检索类工具。"""
    doc_ids = list(document_ids)

    def search_evidence(args):
        query = str(args.get('query') or '').strip()
        if not query:
            return {'degraded': '缺少 query 参数', 'evidence': []}
        ids = _clean_ids(args.get('document_ids'), doc_ids)
        limit = int(args.get('limit') or 6)
        if len(ids) <= 1:
            hits = retrieve(query, ids, limit=limit)
            return {'evidence': [_row_to_evidence(h) for h in hits]}
        # 多篇论文时按篇均衡取，否则长论文会挤掉短论文的全部命中。
        # 实测：同时搜 BERT 和 Transformer，"training hardware" 曾得到 5:1 的分布，
        # 模型因此拿不到 Transformer 的硬件信息，只能承认无话可说。
        per_paper = max(2, limit // len(ids) + 1)
        merged, seen = [], set()
        for doc_id in ids:
            for hit in retrieve(query, [doc_id], limit=per_paper):
                if hit['id'] in seen:
                    continue
                seen.add(hit['id'])
                merged.append(_row_to_evidence(hit))
        # 按论文轮转排序，避免同一篇的证据连续堆积、把另一篇挤到后面
        buckets = {}
        for item in merged:
            buckets.setdefault(item['document_id'], []).append(item)
        ordered = []
        while any(buckets.values()):
            for doc_id in ids:
                if buckets.get(doc_id):
                    ordered.append(buckets[doc_id].pop(0))
        return {'evidence': ordered[:limit + len(ids)]}

    def read_section(args):
        """按章节读全文。检索片段不连续时用它看完整上下文。

        决策：默认返回整节（最多 20000 字符），而不是固定 12 块。
        实测 BERT 的 A.2 节有 20 多块，固定 LIMIT 12 会让模型每次都只看到开头，
        于是反复读同一节、始终拿不到硬件那句，最后误判"没有"。
        """
        section = str(args.get('section') or '').strip()
        doc_id = _resolve_doc(args.get('document_id'), doc_ids)
        if not section or not doc_id:
            return {'degraded': '缺少 section 或 document_id', 'evidence': []}
        keyword = str(args.get('contains') or '').strip().lower()
        with connect() as con:
            rows = con.execute(
                '''SELECT b.*, d.title, p.source, d.id AS doc_id FROM blocks b
                   JOIN documents d ON d.id=b.document_id
                   LEFT JOIN pages p ON p.document_id=b.document_id AND p.page=b.page
                   WHERE b.document_id=? AND b.section=? AND b.kind IN ('paragraph','list','table','caption','formula')
                   ORDER BY b.page, b.seq LIMIT 200''', (doc_id, section)).fetchall()
        evidence = [{'id': r['id'], 'document_id': doc_id, 'page': r['page'], 'text': r['text'] or '',
                     'section': r['section'], 'kind': r['kind'], 'block_id': r['id'],
                     'title': r['title'], 'bbox': json.loads(r['bbox']),
                     'file_url': f"/api/documents/{doc_id}/file#page={r['page']}"} for r in rows if (r['text'] or r['html'])]
        if not evidence:
            return {'degraded': f'第 {section} 节没有可读内容', 'evidence': []}
        if keyword:
            # 模型说"这节里应该有 GPU"，就把它关心的段落排到最前面，避免被前面的长文淹没
            hits = [e for e in evidence if keyword in (e['text'] or '').lower()]
            if hits:
                evidence = hits + [e for e in evidence if e not in hits]
            else:
                return {'degraded': f'第 {section} 节里没有出现「{keyword}」', 'evidence': evidence[:6]}
        return {'evidence': evidence[:60]}

    def extract_table(args):
        """抽表格的结构化内容。参数值、设备数量通常在表里。

        决策：指定页码查不到时，退回全篇表格并说明。
        实测：模型会凭印象给页码（如"表 6 在第 9 页"），而论文的页码对不上，
        直接返回 0 条会让它以为"没表格"、反复用同一页码重试直到预算耗尽。
        """
        doc_id = _resolve_doc(args.get('document_id'), doc_ids)
        if not doc_id:
            # 多篇时 document_id 归一不了就明说，不要拿第一篇的表冒充被问的那篇。
            return {'degraded': '无法确定是哪篇文献的表格：请给出 document_id（多篇时不能省略）',
                    'evidence': []}
        page = args.get('page')
        sql = "SELECT b.*, d.title FROM blocks b JOIN documents d ON d.id=b.document_id WHERE b.document_id=? AND b.kind='table'"
        params = [doc_id]
        degraded = None
        if page:
            try:
                params.append(int(page))
            except (TypeError, ValueError):
                params = [doc_id]
        if page and params.__len__() > 1:
            sql += ' AND b.page=?'
        sql += ' ORDER BY b.page, b.seq LIMIT 8'
        with connect() as con:
            rows = con.execute(sql, params).fetchall()
            if not rows and page:
                # 页码没命中：退回全篇，并告诉模型每张表实际在第几页
                rows = con.execute(
                    "SELECT b.*, d.title FROM blocks b JOIN documents d ON d.id=b.document_id "
                    "WHERE b.document_id=? AND b.kind='table' ORDER BY b.page, b.seq LIMIT 8",
                    [doc_id]).fetchall()
                pages = sorted({r['page'] for r in rows})
                degraded = (f'第 {page} 页没有表格；表格实际在第 {pages} 页，以下是这些表'
                            if pages else f'第 {page} 页没有表格，且本篇未解析出任何表格')
        out = []
        diagram_like = 0
        for r in rows:
            text = r['html'] or r['text'] or ''
            # 识别"图被误判成表"：单元格里几乎没有成句英文，也没有数字，多为单个符号/字母
            plain = ' '.join(re.sub(r'<[^>]+>', ' ', text).split())
            words = re.findall(r'[A-Za-z]{3,}', plain)
            # 判据看"多位数占比"而不是词数：Pythia 的图例是
            # '0.60 0.58 Pythia 410M ...'——词少但数据密集，是真数据。
            # 示意图则是 'E[CLS] E 1 ...' 这种，多位数几乎没有。
            numbers = re.findall(r'\d{2,}', plain)
            tokens = plain.split()
            digit_ratio = len(numbers) / max(len(tokens), 1)
            if not numbers or (len(words) < 8 and digit_ratio < 0.15):
                diagram_like += 1
            out.append({'id': r['id'], 'document_id': doc_id, 'page': r['page'], 'text': text,
                        'section': r['section'], 'kind': 'table', 'block_id': r['id'],
                        'title': r['title'], 'bbox': json.loads(r['bbox']),
                        'file_url': f"/api/documents/{doc_id}/file#page={r['page']}"})
        if not out:
            # 全篇没有 table 块时，不要说"这页没有表"就完事——
            # 实测 GPT-3 的模型规模表被解析成了普通段落，全篇 table 块数为 0，
            # 模型会反复换页码重试直到预算耗尽。必须明确指出数据在段落里。
            with connect() as con:
                total = con.execute("SELECT count(*) c FROM blocks WHERE document_id=? AND kind='table'",
                                    (doc_id,)).fetchone()['c']
            if total == 0:
                return {'degraded': '本篇没有解析出任何表格块；表格数据可能已被解析成普通段落，'
                                    '请改用 search_evidence 检索具体数值（如 "nlayers dmodel nheads"）。',
                        'evidence': []}
            return {'degraded': f'没有找到表格（page={page}），本篇共有 {total} 个表格块', 'evidence': []}
        if diagram_like == len(out):
            note = (f'这一页的 {len(out)} 个"表格"看起来是架构示意图而不是数据表，'
                    '里面没有可用的数值。请改用 search_evidence 找描述配置的文字段落。')
            degraded = f'{degraded}；{note}' if degraded else note
        return {'evidence': out, 'degraded': degraded}

    def search_arxiv(args):
        """在 arXiv 找论文；给了 fetch_id 就顺手下载入库，让模型能接着读正文。

        决策：检索和入库合并成一个工具，而不是拆成两个。
        理由：拆开后模型要记住"上一步拿到的编号"，实测它会丢掉；
        而且"搜到但读不了"正是之前补库链路断掉的形态。
        入库是慢操作（下载 + 解析），所以只在显式给 fetch_id 时才做。
        """
        query = str(args.get('query') or '').strip()
        fetch_id = str(args.get('fetch_id') or '').strip()
        if not arxiv_search:
            return {'degraded': '未配置 arXiv 检索', 'evidence': []}
        if fetch_id:
            if not arxiv_fetch:
                return {'degraded': '未配置 arXiv 下载能力', 'evidence': []}
            try:
                fetched = arxiv_fetch(fetch_id)
            except Exception as exc:  # noqa: BLE001
                return {'degraded': f'arXiv:{fetch_id} 下载失败：{exc}', 'evidence': []}
            doc_id, title = fetched[0], fetched[1]
            # 已有文档时不再下载，第三项标记"复用"。轨迹里要能看出来，
            # 否则"这步入库了"会误导读者以为又下了一份 PDF。
            reused = bool(fetched[2]) if len(fetched) > 2 else False
            # 入库后立刻用问题检索新论文，避免模型再花一步"猜关键词"
            if doc_id not in doc_ids:
                doc_ids.append(doc_id)
            # 用"用户的问题"检索，而不是这次的 query——模型在 fetch 步骤往往填的是论文标题，
            # 拿标题去检索新论文只能命中首页，拿问题才能命中"训练用了几个 TPU"那种段落。
            hits = retrieve(question, [doc_id], limit=4) if question else []
            return {'evidence': hits, 'degraded': None if hits else
                    f'arXiv:{fetch_id}（{title}）已入库，但没检索到相关段落，可换关键词再查',
                    'fetched': {'document_id': doc_id, 'title': title, 'reused': reused}}
        try:
            hits = arxiv_search(query) or []
        except Exception as exc:  # noqa: BLE001
            return {'degraded': f'arXiv 检索失败：{exc}', 'evidence': []}
        if not hits:
            # 降级：换关键词再试一次
            try:
                hits = arxiv_search(query.replace(' ', '+')) or []
            except Exception:  # noqa: BLE001
                hits = []
        # id 放最前面：模型要把它原样填进 fetch_id，埋在句子末尾实测会被漏掉。
        return {'evidence': [{'id': h.get('id', ''), 'document_id': '', 'page': 0,
                              'text': (f"arxiv_id={h.get('id','')} | {h.get('title','')} | "
                                       f"{(h.get('summary') or '')[:200]}"),
                              'section': None, 'kind': 'arxiv', 'source': 'arxiv',
                              'arxiv_id': h.get('id', '')} for h in hits[:3]],
                'degraded': None if hits else
                'arXiv 未找到相关论文；换更简短的英文关键词（2-3 个词通常比长句更准）'}


    def compare_papers(args):
        """结构化多篇对比：按字段逐项取证，返回表格而不是一段话。

        为什么需要这个工具：决策循环产出的是自然语言，回答"哪篇用了多少 TPU"没问题，
        但回答"按训练目标/硬件/步数逐项列出"就力不从心——它会把几项混成一段。
        项目里本来就有 find_cells（11 个字段、逐篇逐字段取证、缺口显式标注），
        之前只被旧的固定流水线使用，模型调不到。现在包成工具，由模型决定要不要用。
        """
        fields = [str(f).strip() for f in (args.get('fields') or []) if str(f).strip()]
        # 模型会直接用中文标签或自然语言写字段（"训练硬件"/"GPU/TPU 数量"）。
        # 硬性拒绝会让它反复试错：实测补库任务里，6 步预算被字段名烧掉 3 步，
        # 最后没步数作答。标签本就在 FIELDS 里，映射回 key 比让模型猜更省。
        fields = [_canonical_field(f) for f in fields]
        available = sorted(FIELDS)
        if not fields:
            from .compare_plan import DEFAULT_FIELDS, requested_fields
            fields = list(requested_fields(question) or DEFAULT_FIELDS)
        unknown = [f for f in fields if f not in FIELDS]
        if unknown:
            return {'degraded': f'不支持的对比字段 {unknown}；可用字段：{available}', 'evidence': []}
        ids = _clean_ids(args.get('document_ids'), doc_ids)
        if len(ids) < 2:
            return {'degraded': '对比至少需要两篇已入库论文（document_ids 给两个以上）', 'evidence': []}
        with connect() as con:
            rows = con.execute(
                f"SELECT id,filename,title,arxiv_id FROM documents "
                f"WHERE id IN ({','.join('?' * len(ids))})",
                ids).fetchall()
        # 必须按调用方给的顺序重排：SQL IN 不保证返回顺序，而对比表的列顺序
        # 决定了"哪个数据属于哪篇论文"。顺序一乱就是张冠李戴，
        # 而且这种错误看不出异常——答案读起来通顺，只是归属反了。
        by_id = {r['id']: dict(r) for r in rows}
        papers = [by_id[i] for i in ids if i in by_id]
        if len(papers) < 2:
            return {'degraded': '指定的论文不足两篇，无法对比', 'evidence': []}
        try:
            # 变体解析必须带上：问"最大模型的总参数"时，不区分模型档位会把小模型也算进来。
            # 这段逻辑本来只在旧流水线里，包装成工具时漏了会导致"能对比但对比错"。
            from .comparison_facts import requested_parameter_variants
            parameter_variants = requested_parameter_variants(question) if 'parameters' in fields else ()
            cells, evidence = find_cells('agent', papers, fields, {}, parameter_variants)
        except Exception as exc:  # noqa: BLE001
            return {'degraded': f'对比取证失败：{exc}', 'evidence': []}
        # 转成模型能读的紧凑文本：一行一个字段，缺失显式写"未找到"
        titles = {p['id']: (p['title'] or p['filename'])[:40] for p in papers}
        lines = []
        for row in cells:
            parts = []
            for cell in row['cells']:
                name = titles[cell['document_id']]
                parts.append(f'{name}: ' + '；'.join(_cell_parts(cell)))
            lines.append(f"[{row['key']}] " + ' || '.join(parts))
        ev = [{'id': e.get('id', ''), 'document_id': e.get('document_id'), 'page': e.get('page'),
               'section': e.get('section'), 'text': e.get('text') or e.get('quote') or '',
               'kind': 'comparison_table', 'source': 'comparison'}
              for e in evidence.values()] if isinstance(evidence, dict) else list(evidence or [])
        # 复合字段（如训练步数/耗时）的数字在 excerpts 的 display/quote 里，不在顶层 quote。
        # 把与每个对比格子相关的证据文本都并进该证据的 text，供裁判做数字与归属核验；
        # 原文定位用的 page/bbox 不在这里改，仍由 comparison.sources 完整保留。
        cell_doc = {}
        for row in cells:
            for cell in row['cells']:
                cell_doc.setdefault(cell['document_id'], []).extend(_atom_parts(cell))
        for e in ev:
            doc_id = e.get('document_id')
            if doc_id and doc_id in cell_doc:
                extra = [part for part in cell_doc[doc_id] if part not in (e.get('text') or '')]
                if extra:
                    e['text'] = (e.get('text') or '') + '\n' + '\n'.join(extra)
        # 结构化产物单独带回，供任务出口使用：前端的分项对比表、单元格高亮、
        # 报告下载都依赖 papers/rows/findings 和带坐标的证据。
        # 证据按 id 原样保留（含 title/file_url/bbox/table），不在这里压缩——
        # 压缩成 text/page 就丢了"点开原文到第几页第几行"的定位信息。
        sources = {e['id']: e for e in (evidence if isinstance(evidence, list) else evidence.values())
                   if isinstance(e, dict) and e.get('id')}
        columns = [{'id': p['id'], 'title': p.get('title') or p.get('filename') or '',
                    'filename': p.get('filename') or ''} for p in papers]
        try:
            from .comparison_facts import grounded_findings
            findings = grounded_findings(papers, cells)
        except Exception:  # noqa: BLE001
            # findings 是增强项（跨论文结论），取不到不应让整张表作废
            findings = []
        summary = '\n'.join(lines) or '没有取到任何字段'
        # 格子里已核实的值（含复合字段的训练步数/耗时）单独列成简短摘要：
        # 这个列表是给模型读的，`_cell_parts` 已经覆盖了三层（顶层 quote → excerpts
        # 的 display → excerpts 的 quote）。旧实现只把 excerpt 放进原子池供裁判用，
        # 模型拿到的是被通用截断后的正文，结果"表里有 1,000,000、模型说原文未报告"。
        value_lines = []
        for row in cells:
            parts = []
            for cell in row['cells']:
                name = titles[cell['document_id']]
                verified = [item.get('display') or (item.get('quote') or '')[:80]
                            for item in (cell.get('excerpts') or [])
                            if isinstance(item, dict) and item.get('status') == 'verified_excerpt']
                if not verified:
                    continue
                parts.append(f"{name}: " + '；'.join(dict.fromkeys(v for v in verified if v)))
            if parts:
                value_lines.append(f"[{row['key']}] " + ' || '.join(parts))
        cmp_text = '结构化对比结果：\n' + summary
        if value_lines:
            cmp_text += '\n\n已核实字段摘要（原文值，可直接引用；缺失的字段未列出）：\n' + '\n'.join(value_lines)
        return {'evidence': [*ev, {'id': 'cmp-summary', 'document_id': '', 'page': 0, 'section': None,
                                    'kind': 'comparison_summary', 'source': 'comparison',
                                    'text': cmp_text}],
                'comparison': {'papers': columns, 'rows': cells, 'findings': findings,
                               'sources': sources},
                'degraded': None if lines else '没有任何字段取到证据'}

    def trace_lineage(args):
        """脉络：开放问题原句 + 引用关系（参考文献原文）+ 可选库外候选。

        这里刻意不判断"是否解决"：工具只给可核对的材料，
        结论必须由模型读正文得出并写进答案，否则幻觉就从模型跑到了工具里。
        """
        from . import lineage
        target = _resolve_doc(args.get('document_id'), doc_ids)
        if not target:
            return {'degraded': '缺少 document_id：请指明要追溯哪篇论文（留下开放问题的那篇）',
                    'evidence': []}
        others = args.get('other_ids')
        if others:
            cleaned = [d for d in _clean_ids(others, doc_ids) if d != target]
            others = cleaned or None
        else:
            others = None
        topic = str(args.get('topic') or '').strip() or None
        return lineage.build(target, other_ids=others, topic=topic, arxiv_search=arxiv_search)

    def lookup_metadata(args):
        """查外部权威元数据：被引次数、发表 venue、DOI、开放获取地址。

        这条工具存在的意义不是"再多一个数据源"，而是把**外部 API 调用**变成可观测的一步：
        模型可以拿它判断一篇论文该不该读、值不值得引用，前端 trace 里也能看到
        "它为了回答这个问题，真的去问了 OpenAlex/Crossref"。
        """
        from . import scholar
        doc_id = _resolve_doc(args.get('document_id'), doc_ids)
        title = str(args.get('title') or '').strip() or None
        doi = str(args.get('doi') or '').strip() or None
        arxiv_id = str(args.get('arxiv_id') or '').strip() or None
        if doc_id and not (title or doi or arxiv_id):
            with connect() as con:
                row = con.execute('SELECT title, arxiv_id FROM documents WHERE id=?', (doc_id,)).fetchone()
            if row:
                title = row['title']
                arxiv_id = arxiv_id or (row['arxiv_id'] or None)
        result = scholar.lookup(title=title, doi=doi, arxiv_id=arxiv_id)
        if result.get('metadata'):
            result['summary'] = scholar.describe(result['metadata'])
            # 元数据不是原文证据，不能混进 evidence 列表（会污染答案的溯源），
            # 但必须给模型一段可读文本，否则它拿到的是一坨 JSON、等于没看见。
            result['text'] = '外部元数据：' + result['summary']
        return result

    def make_diagram(args):
        """把库内引用关系画成 TikZ / Graphviz / Mermaid 脚本。

        官方 d 组原话是「生成 TikZ / Graphviz / Mermaid / Matplotlib 拓扑图脚本」。
        和"再输出一种字符串"不同，这里的数据来自真实引用边：节点权重用 PageRank，
        所以"哪个放中间"是算出来的，不是排版随手排的。用户拿到的是能直接贴进论文的脚本。
        """
        from . import diagrams, library_tools
        fmt = str(args.get('format') or 'tikz').strip()
        ids = _clean_ids(args.get('document_ids'), doc_ids)
        if not ids:
            return {'degraded': '没有可画的文献，先检索或指定 document_ids。', 'text': ''}
        try:
            graph = library_tools.citation_graph(ids)
            result = diagrams.from_citation_graph(graph, fmt)
        except ValueError as exc:
            return {'degraded': str(exc), 'text': ''}
        result['format'] = result.get('format') or fmt
        result['text'] = (f'已按 {len(graph.get("edges") or [])} 条引用关系生成 '
                          f'{result["nodes"]} 个节点的 {result["format"]} 脚本：\n'
                          + result['text'])
        return result

    return {
        'search_evidence': {
            'when': '在已入库论文中检索原文片段（最常用，找证据从它开始）',
            'args': {'query': '英文关键词', 'document_ids': '可选，限定论文'},
            'run': search_evidence,
        },
        'read_section': {
            'when': ('读取某篇论文某一节的完整内容（检索片段被截断、需要上下文时用）。'
                     '可选 contains 参数：填你在找的关键词，命中的段落会排到最前。'),
            'args': {'section': '章节编号如 5.2', 'document_id': '论文 id', 'contains': '可选，要找的关键词'},
            'run': read_section,
        },
        'extract_table': {
            'when': '抽取表格（参数值、设备数量、分数通常在表里）',
            'args': {'page': '页码，可选', 'document_id': '论文 id'},
            'run': extract_table,
        },
        'compare_papers': {
            'when': ('需要把多篇论文按同一组字段逐项列出时用它（例如"比较训练目标/硬件/步数"）。'
                     '它返回结构化表格，缺项会写"未找到"。单篇问答不要用它。'),
            'args': {'document_ids': '要对比的论文 id，至少两个',
                     'fields': f'字段列表，可选：{sorted(FIELDS)}'},
            'run': compare_papers,
        },
        'search_arxiv': {
            'when': ('库里缺论文时先去 arXiv 找（只填 query）。找到后若要读它的正文，'
                     '再调用一次并填 fetch_id——系统会下载、解析入库，然后直接返回该论文的相关段落。'
                     '不要用已入库论文的正文来回答这一步。'),
            'args': {'query': '英文检索词',
                     'fetch_id': '可选，arXiv 编号如 1810.04805，填了就会下载入库并检索正文'},
            'run': search_arxiv,
        },
        'trace_lineage': {
            'when': ('问题在问"这篇论文自己说没做完的事，后来的工作接了吗""谁继承了/解决了它的遗留问题"'
                     '这类脉络时用它。返回 ① 原文里 future work / remains open 的原句（带页码，可直接引用）'
                     '② 库内论文的参考文献里是否真的出现它的标题（一手证据）③ 可选：按 topic 找库外候选。'
                     '注意引用≠解决：要判断"是否解决"必须再读那篇论文的正文取证，不能只看标题或摘要。'),
            'args': {'document_id': '目标论文 id（留下开放问题的那篇）',
                     'other_ids': '可选，要检查是否引用了它的论文 id 列表；不填则查库内全部',
                     'topic': '可选，追库外候选时的英文检索词（如 local attention long sequence）'},
            'run': trace_lineage,
        },
        'lookup_metadata': {
            'when': ('要判断一篇论文在学术界的份量（被引次数、发表在哪里、有没有开放获取版本）时用它。'
                     '它调的是库外的 OpenAlex / Crossref，不是本地文献库——所以它给的只是指标，'
                     '不能当正文证据用。库里论文直接填 document_id 即可。'),
            'args': {'document_id': '可选，库内论文 id（自动用它的标题去查）',
                     'title': '可选，论文标题', 'doi': '可选', 'arxiv_id': '可选，如 1706.03762'},
            'run': lookup_metadata,
        },
        'make_diagram': {
            'when': ('用户要"把引用关系画出来""生成 TikZ / Graphviz / Mermaid 图"时用它。'
                     '数据来自库内真实引用边，节点大小按 PageRank——画出来的是证据，不是示意图。'
                     '它只产出脚本文本，不渲染图片。'),
            'args': {'format': 'tikz | dot | mermaid，默认 tikz',
                     'document_ids': '可选，要画的论文 id 列表；不填则用当前任务的库'},
            'run': make_diagram,
        },
    }

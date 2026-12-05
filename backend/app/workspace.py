"""Web entry points for the remaining contest modules."""
import json
import re
from concurrent.futures import TimeoutError
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from . import agent, arxiv, authoring, bilingual, diagrams, discovery, intext, library_tools
from .comparison import local_paper
from .config import VERIFY
from .db import connect
from .documents import PDF_POOL

router = APIRouter(prefix='/api', tags=['research workspace'])


def paper(doc_id):
    with connect() as con:
        row = con.execute('SELECT * FROM documents WHERE id=?', (doc_id,)).fetchone()
    if row is None:
        raise HTTPException(404, '文献不存在。')
    if row['status'] not in ('ready', 'partial', 'needs_ocr'):
        raise HTTPException(409, '文献还在处理，请等待解析。')
    return row


def check_page(doc_id, page):
    row = paper(doc_id)
    if not 1 <= page <= row['page_count']:
        raise HTTPException(404, '页码不存在。')
    return row


def pdf_operation(function, *args):
    future = PDF_POOL.submit(function, *args)
    try:
        return future.result(timeout=25)
    except TimeoutError as exc:
        future.cancel()
        raise HTTPException(503, 'PDF 处理队列繁忙，请稍后重试。') from exc
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(422, 'PDF 页面读取失败。') from exc


@router.get('/read/{doc_id}')
def reading_index(doc_id: str):
    paper(doc_id)
    row, pages = library_tools.paper_and_pages(doc_id)
    result = pdf_operation(library_tools.inspect_pdf, doc_id)
    result['outline'] = result['outline'] or library_tools.outline_from_text(pages)
    result['references'] = library_tools.bibliography(pages)[:180]
    abstract = re.search(r'(?im)^\s*abstract\s*\n([\s\S]{1,3500}?)(?=\n\s*(?:1\s+)?Introduction\b|\Z)', pages[0]['text']) if pages else None
    result['abstract'] = abstract[1].strip() if abstract else ''
    result['title'] = row['title']
    return result


@router.get('/read/{doc_id}/pages/{page}')
def reading_page(doc_id: str, page: int, language: Literal['Chinese', 'English'] = 'Chinese',
                 evidence_id: str | None = Query(None, max_length=100)):
    check_page(doc_id, page)
    with connect() as con:
        row = con.execute('SELECT text,source FROM pages WHERE document_id=? AND page=?', (doc_id, page)).fetchone()
        anchor = con.execute('SELECT bbox FROM chunks WHERE id=? AND document_id=? AND page=?',
                             (evidence_id, doc_id, page)).fetchone() if evidence_id else None
        if anchor is None and evidence_id:
            anchor = con.execute('SELECT bbox FROM table_anchors WHERE id=? AND document_id=? AND page=?',
                                 (evidence_id, doc_id, page)).fetchone()
    text = row['text'] if row else ''
    highlight = pdf_operation(library_tools.page_anchor, doc_id, page, json.loads(anchor['bbox'])) if anchor else None
    return {'text': text, 'source': row['source'] if row else 'native',
            'highlight': highlight,
            'translation': authoring.get_translation(doc_id, page, text, language),
            'citations': list(dict.fromkeys(re.findall(r'\[[1-9][0-9]{0,3}\]', text)))[:40]}


@router.get('/read/{doc_id}/pages/{page}/image')
def page_image(doc_id: str, page: int):
    check_page(doc_id, page)
    return Response(pdf_operation(library_tools.render_page, doc_id, page), media_type='image/png',
                    headers={'Cache-Control': 'private, max-age=300'})


@router.get('/read/{doc_id}/citations')
def citation_index(doc_id: str):
    """正文引用 ↔ 参考文献条目的双向索引。

    "一键无损跳转"的关键不在跳，而在**无损**：跳到第 12 页不算数，要跳到那一条。
    对不上的编号（正文引用了库里没有的条目）不会做成可点，而是如实列出来 ——
    与其猜一个页码相近的条目带人过去，不如承认这条没解析出来。
    """
    paper(doc_id)
    return intext.index(doc_id)


@router.get('/read/{doc_id}/blocks')
def page_blocks(doc_id: str, page: int = Query(1, ge=1)):
    check_page(doc_id, page)
    return {'blocks': intext.page_blocks(doc_id, page)}


@router.get('/read/{doc_id}/pages/{page}/structure')
def page_structure(doc_id: str, page: int):
    check_page(doc_id, page)
    return pdf_operation(library_tools.inspect_pdf, doc_id, page)


class TranslationRange(BaseModel):
    start: int = Field(ge=1)
    end: int = Field(ge=1)
    language: Literal['Chinese', 'English'] = 'Chinese'


def require_model():
    if not authoring.model_enabled():
        raise HTTPException(409, '请先在后端配置可用的模型服务。')


@router.get('/read/{doc_id}/aligned')
def aligned_reading(doc_id: str, start: int = Query(1, ge=1), end: int | None = Query(None, ge=1),
                    language: Literal['Chinese', 'English'] = 'Chinese'):
    """中英对照段（按块对齐）。返回的 segments 两侧共用 id，前端按 index 对齐渲染。

    这个接口不需要模型：没有译文时状态是 pending，右侧显示原文并标注"待翻译"，
    双栏同步滚动仍然可用（对齐是结构层保证的，不是模型保证的）。
    """
    row = check_page(doc_id, start)
    end = min(max(start, end or start), row['page_count'])
    if end - start >= 20:
        raise HTTPException(422, '单次对照最多 20 页，请缩小范围。')
    return bilingual.segments(doc_id, start, end, language)


class AlignedRange(BaseModel):
    start: int = Field(ge=1)
    end: int | None = Field(default=None, ge=1)
    language: Literal['Chinese', 'English'] = 'Chinese'
    limit: int = Field(default=bilingual.BATCH_LIMIT, ge=1, le=bilingual.BATCH_LIMIT)


@router.post('/read/{doc_id}/aligned/translate')
def aligned_translate(doc_id: str, body: AlignedRange):
    """翻一批待译块。前端循环调用直到 remaining 归零，用于显示进度。

    为什么不做成后台任务：对照阅读是交互动作，用户盯着这一页等；
    一次请求只翻 limit 个块（默认 12），失败自动折半降级，
    不会出现"点了翻译、进度条走 30 秒、最后整页失败"的情况。
    """
    row = check_page(doc_id, body.start)
    require_model()
    end = min(max(body.start, body.end or body.start), row['page_count'])
    return bilingual.translate_pending(doc_id, body.start, end, body.language, body.limit)


@router.post('/read/{doc_id}/translate', status_code=202)
def queue_translation(doc_id: str, body: TranslationRange):
    row = check_page(doc_id, body.start)
    if body.start > body.end or body.end > row['page_count'] or body.end - body.start >= 60:
        raise HTTPException(422, '请选择有效页码范围，每次最多翻译 60 页。')
    require_model()
    task_id = uuid4().hex
    with connect() as con:
        con.execute('INSERT INTO tasks(id,question,document_ids) VALUES (?,?,?)',
                    (task_id, f'翻译第 {body.start}–{body.end} 页 · {row["title"]}', json.dumps([doc_id])))
    agent.TASK_POOL.submit(authoring.translate_pages, task_id, doc_id, body.start, body.end, body.language)
    return {'id': task_id, 'status': 'queued'}


@router.get('/read/{doc_id}/translation.md')
def export_translation(doc_id: str, language: Literal['Chinese', 'English'] = 'Chinese'):
    row, pages = library_tools.paper_and_pages(paper(doc_id)['id'])
    lines = [f'# {row["title"]}', '']
    for page in pages:
        translated = authoring.get_translation(doc_id, page['page'], page['text'], language)
        if translated is not None:
            lines.extend((f'## 第 {page["page"]} 页', translated, ''))
    if len(lines) == 2:
        raise HTTPException(404, '暂无可导出的译文。')
    return PlainTextResponse('\n'.join(lines), headers={'Content-Disposition': 'attachment; filename="translation.md"'})


class TextTranslation(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    language: Literal['Chinese', 'English']


@router.post('/translate')
def translate(body: TextTranslation):
    require_model()
    try:
        return {'translation': authoring.translate_text(body.text, body.language)}
    except ValueError as exc:
        raise HTTPException(502, str(exc)) from exc
    except (httpx.HTTPError, KeyError, TypeError) as exc:
        raise HTTPException(502, '翻译服务暂不可用。') from exc


def search_arxiv(query):
    try:
        with httpx.Client(verify=VERIFY, timeout=httpx.Timeout(18, connect=8)) as client:
            return arxiv.search_papers(client, query)
    except (ValueError, httpx.HTTPError) as exc:
        raise HTTPException(502, 'arXiv 检索未完成，请检查关键词或稍后重试。') from exc


@router.get('/literature/search')
def literature_search(query: str = Query(min_length=1, max_length=240)):
    return search_arxiv(query)


class PaperImport(BaseModel):
    arxiv_id: str = Field(max_length=30)


@router.post('/literature/import', status_code=202)
def literature_import(body: PaperImport):
    identifier = arxiv.paper_id(body.arxiv_id)
    if identifier is None:
        raise HTTPException(422, '请输入有效 arXiv 编号。')
    existing = local_paper(identifier)
    if existing:
        return {'id': existing['id'], 'reused': True}
    try:
        with httpx.Client(verify=VERIFY, timeout=httpx.Timeout(20, connect=8)) as client:
            return {'id': arxiv.download_pdf(client, identifier), 'reused': False}
    except (ValueError, httpx.HTTPError) as exc:
        raise HTTPException(502, 'arXiv PDF 下载未完成，请稍后重试。') from exc


class TopicRequest(BaseModel):
    query: str = Field(min_length=1, max_length=240)
    interval_minutes: int = Field(default=60, ge=15, le=1440)


def topic_row(topic_id):
    with connect() as con:
        row = con.execute('SELECT * FROM tracked_topics WHERE id=?', (topic_id,)).fetchone()
    if row is None:
        raise HTTPException(404, '追踪主题不存在。')
    return row


@router.get('/literature/topics')
def topics():
    with connect() as con:
        rows = con.execute('SELECT * FROM tracked_topics ORDER BY query').fetchall()
    return [discovery.topic_view(row) for row in rows]


@router.post('/literature/topics', status_code=201)
def create_topic(body: TopicRequest):
    query = body.query.strip()
    if not query:
        raise HTTPException(422, '请输入追踪主题。')
    with connect() as con:
        con.execute('''INSERT INTO tracked_topics(id,query,interval_minutes,next_at) VALUES (?,?,?,0)
                       ON CONFLICT(query) DO UPDATE SET interval_minutes=excluded.interval_minutes''',
                    (uuid4().hex, query, body.interval_minutes))
        row = con.execute('SELECT * FROM tracked_topics WHERE query=?', (query,)).fetchone()
    return discovery.topic_view(row)


@router.post('/literature/topics/{topic_id}/refresh')
def refresh_topic(topic_id: str):
    topic_row(topic_id)
    discovery.refresh_topic(topic_id, force=True)
    return discovery.topic_view(topic_row(topic_id))


class Feedback(BaseModel):
    paper_id: str = Field(max_length=30)
    rating: Literal[-1, 0, 1]


@router.post('/literature/topics/{topic_id}/feedback')
def topic_feedback(topic_id: str, body: Feedback):
    row = topic_row(topic_id)
    if not any(item['id'] == body.paper_id for item in json.loads(row['results'])):
        raise HTTPException(404, '该论文不在主题的最新结果中。')
    with connect() as con:
        con.execute('''INSERT INTO topic_feedback VALUES (?,?,?) ON CONFLICT(topic_id,paper_id)
                       DO UPDATE SET rating=excluded.rating''', (topic_id, body.paper_id, body.rating))
    return discovery.topic_view(row)


@router.delete('/literature/topics/{topic_id}', status_code=204)
def delete_topic(topic_id: str):
    with connect() as con:
        con.execute('DELETE FROM tracked_topics WHERE id=?', (topic_id,))


class Selection(BaseModel):
    document_ids: list[str] = Field(min_length=1, max_length=24)


@router.post('/graph')
def graph(body: Selection):
    for doc_id in body.document_ids:
        paper(doc_id)
    return library_tools.citation_graph(body.document_ids)


class OutlineRequest(Selection):
    idea: str = Field(min_length=2, max_length=2500)


class DiagramRequest(Selection):
    format: Literal['tikz', 'dot', 'graphviz', 'mermaid'] = 'tikz'


@router.post('/graph/diagram')
def graph_diagram(body: DiagramRequest):
    """把当前引用拓扑导出成能直接编译的图脚本。

    和 `/api/graph` 的区别：那个给前端画 SVG，这个给用户贴进论文。
    官方 d 组点名要 TikZ / Graphviz / Mermaid，所以三种都给。
    """
    for doc_id in body.document_ids:
        paper(doc_id)
    try:
        return diagrams.from_citation_graph(library_tools.citation_graph(body.document_ids), body.format)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post('/write/outline')
def write_outline(body: OutlineRequest):
    return authoring.outline(body.idea.strip(), [paper(doc_id) for doc_id in dict.fromkeys(body.document_ids)])


@router.post('/write/chart')
async def chart(file: UploadFile = File(...), kind: Literal['bar', 'line', 'radar'] = Form('bar'),
                label: str = Form('', max_length=120), value: str = Form('', max_length=120)):
    try:
        raw = await file.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise HTTPException(413, 'CSV 文件应小于 1 MB。')
        return authoring.chart_data(raw, kind, label, value)
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        await file.close()


def comparison_report(task, base_url):
    result = task['result']
    table = result['comparison']
    sources = {source['id']: source for source in result['evidence']}
    def citation(source, quote):
        page = ' '.join(quote.splitlines())
        ocr = ' · OCR' if source.get('source') == 'ocr' else ''
        table = source.get('table')
        cell = ''
        if table:
            heading = ' · '.join(filter(None, (table.get('model'), table['heading'])))
            cell = f" · 表格第 {table['row']} 行第 {table['column']} 列（{heading}）"
        return (f"{page} [{source.get('title') or '原文'} · 第 {source.get('page', 0)} 页{cell}{ocr}]"
                f"({base_url}{source.get('file_url') or ''})")

    lines = ['# ResearchFlow 研究报告', '', '## 研究问题', task['question'], '', '## 论文',
             *[f"- {item['title']} · {item['filename']}" for item in table['papers']]]
    if table.get('findings'):
        lines.extend(('', '## 跨论文结论'))
        for item in table['findings']:
            lines.append(f"- **{item['label']}**。{item['text']}")
            for ref in item['citations']:
                if ref['source_id'] in sources:
                    lines.append('  - ' + citation(sources[ref['source_id']], ref['quote']))
    lines.extend(('', '## 分字段证据'))
    for row in table['rows']:
        lines.extend(('', f"### {row['label']}"))
        for column, cell in zip(table['papers'], row['cells'], strict=True):
            source = sources.get(cell.get('source_id'))
            lines.append(f"- **{column['title']}**")
            for excerpt in cell.get('excerpts', []):
                if excerpt['status'] == 'conflict':
                    lines.append(f"  - **{excerpt['label']} · 证据冲突，待核对**")
                    for alternative in excerpt['alternatives']:
                        cited = sources[alternative['source_id']]
                        ref = citation(cited, alternative['quote'])
                        lines.append(f"    - **{alternative['label']} {alternative['display']}** · {ref}")
                    lines.append('    - 检索词 · ' + ' / '.join(excerpt['searched_queries']))
                    continue
                cited = sources.get(excerpt.get('source_id'))
                value = citation(cited, excerpt['quote']) if cited else '未检得足够证据。'
                measurement = f" {excerpt['display']}" if excerpt.get('display') else ''
                lines.append(f"  - **{excerpt['label']}{measurement}** · {value}")
                lines.append('    - 检索词 · ' + ' / '.join(excerpt['searched_queries']))
            if not cell.get('excerpts'):
                # 扁平 cell 形态（决策循环的 compare_papers 直接返回 find_cells 的结果）：
                # 只有一个 source_id + quote，没有 facets 下的 excerpts 列表。
                # 不处理这一支，报告会对每一格都写"未检得匹配片段"——明明取到了证据。
                if source is not None:
                    mark = ' · 仅候选，待核对' if cell.get('status') == 'candidate' else ''
                    lines.append('  - ' + citation(source, cell.get('quote') or source.get('text') or '') + mark)
                else:
                    lines.append('  - 未检得匹配片段。')
            elif source is not None:
                if cell.get('text'):
                    lines.append(f"  - 模型摘要：{cell['text']}")
                label = '训练设定原文' if cell['status'] == 'verified_excerpt' else '原文候选'
                lines.append(f"  - {label} · " + citation(source, cell['quote']))
            if cell.get('searched_queries'):
                lines.append('  - 检索词：' + '；'.join(cell['searched_queries']))
    rows = []
    for item in table['papers']:
        try:
            rows.append(paper(item['id']))
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
    if rows:
        graph = library_tools.citation_graph([row['id'] for row in rows])
        lines.extend(('', '## 引用关系'))
        for edge in graph['edges']:
            titles = {item['id']: item['title'] for item in table['papers']}
            url = f"{base_url}/api/documents/{edge['source']}/file#page={edge['page']}"
            lines.append(f"- {titles[edge['source']]} → {titles[edge['target']]}。[参考文献原页]({url})")
        if not graph['edges']:
            lines.append('当前范围内未发现可核对的引用边。')
        lines.extend(('', '## 写作提纲', authoring.outline(task['question'], rows)['markdown'].replace('/api/documents/', base_url + '/api/documents/')))
    lines.extend(('', '## 执行记录', *[f"- {event['tool']} · {event['message']}" for event in task['events']]))
    return '\n'.join(lines) + '\n'


def lineage_report(task, base_url):
    """脉络任务的研究报告。

    与对比报告分开：这里没有"字段 × 论文"的表格，只有"论文自己说的话"
    和"谁读过它"。硬塞进对比报告的模板，只会产生一堆空表。
    """
    result = task['result']
    box = result['lineage']
    target = box['target']
    marks = {True: '已引用', False: '未出现', None: '无法核对'}

    def link(doc_id, page):
        return f'{base_url}/api/documents/{doc_id}/file#page={page or 1}'

    lines = ['# ResearchFlow 脉络报告', '', '## 研究问题', task['question'], '',
             '## 目标论文',
             f"- 《{target['title']}》"
             + (f" · arXiv:{target['arxiv_id']}" if target.get('arxiv_id') else '')]
    if box.get('open_problems'):
        # 变量名不能叫 marks：下面"后来者是否读过它"用的是引用三态的 marks，
        # 同名覆盖会让 True 查不到，所有已引用的边都被写成「无法核对」。
        states = {'solved': '已被后续论文解决', 'partial': '部分已解决（只覆盖原文列出的部分落点）',
                  'open': '仍开放', 'unchecked': '无法判定'}
        lines.extend(('', '## 它自己留下的遗留问题'))
        for index, item in enumerate(box['open_problems'], 1):
            status = item.get('status') or {}
            lines.append(f"{index}. 第 {item['page']} 页 · 原文措辞「{item['cue']}」"
                         f" · **{states.get(status.get('verdict'), '无法判定')}**")
            lines.append(f"   > {item['quote']}")
            lines.append(f"   - [原文 · 第 {item['page']} 页]({link(target['document_id'], item['page'])})")
            if status.get('why'):
                lines.append(f"   - 判定依据：{status['why']}")
            for hit in status.get('solved_by') or []:
                lines.append(f"   - 解决证据：《{hit['title']}》（{hit['timeline']}）第 {hit['page']} 页"
                             f"共用语 {('、'.join(hit.get('shared_phrases') or hit.get('shared_terms') or []))}")
                lines.append(f"     > {hit['quote']}")
            for item_link in status.get('examined') or []:
                lines.append(f"   - 已核对正文：《{item_link['title']}》（{item_link['timeline']}）")
    else:
        lines.extend(('', '## 它自己留下的遗留问题',
                      '原文里没有找到 future work / remains open 一类的自述。'))
    if box.get('successors'):
        lines.extend(('', '## 后来的论文是否读过它（依据参考文献区原文）'))
        for item in box['successors']:
            lines.append(f"- 《{item['title']}》 · **{marks.get(item['cites_target'], '无法核对')}**")
            if item.get('quote'):
                lines.append(f"  > {item['quote']}")
            if item.get('page'):
                lines.append(f"  - [参考文献 · 第 {item['page']} 页]"
                             f"({link(item['document_id'], item['page'])})")
            if item.get('why'):
                lines.append(f"  - {item['why']}")
    if box.get('external'):
        lines.extend(('', '## 库外候选（需下载正文才能判断是否解决）'))
        lines.extend(f"- arXiv:{item['id']} · {item['title']}" for item in box['external'])
    lines.extend(('', '## 判读说明',
                  '引用只说明这篇论文读过目标论文，不等于它解决了其中任何一个遗留问题。',
                  '「已解决」是按词面证据判的：后续论文正文里有一句成果句与这条方向共用至少两个实词'
                  '（含一个成短语的重合），且之后再没有论文把它列为未来工作；判不准写「无法判定」。',
                  '每条结论都附提出句与成果句原文，可以人工推翻。'))
    lines.extend(('', '## 执行记录',
                  *[f"- {event['tool']} · {event['message']}" for event in task['events']]))
    return '\n'.join(lines) + '\n'

"""Resolve exact titles and import PDFs from arXiv's fixed public endpoints."""
import hashlib
import re
import threading
import time
from uuid import uuid4
from xml.etree import ElementTree

import httpx

from .config import MAX_UPLOAD, UPLOADS
from .documents import register_pdf, words

ATOM = '{http://www.w3.org/2005/Atom}'
ARXIV_ID = re.compile(r'[0-9]{4}\.[0-9]{4,5}(?:v[1-9][0-9]*)?')
_search_lock = threading.Lock()
_last_search = 0.0


def paper_id(value: str):
    value = re.sub(r'^arxiv:\s*', '', value.strip(), flags=re.I)
    return value if ARXIV_ID.fullmatch(value) else None


def fetch_entries(client: httpx.Client, params):
    global _last_search
    with _search_lock:
        time.sleep(max(0, 3 - (time.monotonic() - _last_search)))
        try:
            response = client.get('https://export.arxiv.org/api/query', params=params)
            response.raise_for_status()
        finally:
            _last_search = time.monotonic()
    return ElementTree.fromstring(response.content).findall(f'{ATOM}entry')


def resolve_title(client: httpx.Client, title: str) -> tuple[str, str]:
    """Only import a title match. Broad terms can identify more than one paper."""
    query = ' '.join(re.findall(r'[\w-]+', title))
    if not query:
        raise ValueError('请输入论文完整标题或 arXiv 编号。')
    entries = fetch_entries(client, {'search_query': f'ti:"{query}"', 'max_results': 5})
    matches = {}
    for entry in entries:
        name = entry.findtext(f'{ATOM}title', '')
        identifier = paper_id(entry.findtext(f'{ATOM}id', '').rsplit('/', 1)[-1])
        if identifier and words(name) == words(title):
            matches[identifier] = ' '.join(name.split())
    if len(matches) != 1:
        raise ValueError('arXiv 没有返回唯一的完整标题匹配，请使用论文的 arXiv 编号。')
    return matches.popitem()


def search_papers(client: httpx.Client, query: str):
    identifier = paper_id(query)
    if identifier:
        params = {'id_list': identifier, 'max_results': 8}
    else:
        # 两种模式分开：
        # - 长词组（像标题）→ 用 ti:"整串" 精确匹配。实测这是唯一能稳定命中经典论文的方法：
        #   'all:BERT AND all:bidirectional AND all:pretraining' 会返回 BEiT 之类无关结果。
        # - 短关键词 → 用 all: 逐词 AND，但按相关性排序。
        #
        # 原先统一用 all:"词1" AND all:"词2" 并按日期倒序，导致查 BERT 这种 2018 年论文时
        # 排在前面的全是新发布的无关文章（实测返回的是"媒体偏见检测""流量分类"）。
        clean = ' '.join(query.split())
        words = re.findall(r'[\w-]+', clean)
        if not words:
            raise ValueError('请输入论文标题、关键词或 arXiv 编号。')
        if len(words) >= 4:
            params = {'search_query': f'ti:"{clean}"', 'max_results': 8, 'sortBy': 'relevance'}
        else:
            params = {'search_query': ' AND '.join(f'all:{term}' for term in words[:8]),
                      'max_results': 8, 'sortBy': 'relevance'}
    papers = []
    for entry in fetch_entries(client, params):
        identifier = paper_id(entry.findtext(f'{ATOM}id', '').rsplit('/', 1)[-1])
        if not identifier:
            continue
        abstract = ' '.join(entry.findtext(f'{ATOM}summary', '').split())
        code = re.search(r'https://github\.com/[\w.-]+/[\w.-]+', abstract)
        papers.append({'id': identifier, 'title': ' '.join(entry.findtext(f'{ATOM}title', '').split()),
                       'abstract': abstract, 'published': entry.findtext(f'{ATOM}published', '')[:10],
                       'authors': [author.findtext(f'{ATOM}name', '') for author in entry.findall(f'{ATOM}author')],
                       'url': f'https://arxiv.org/abs/{identifier}', 'code_url': code[0].rstrip('.') if code else None})
    return papers


def download_pdf(client: httpx.Client, identifier: str, title: str | None = None):
    if not ARXIV_ID.fullmatch(identifier):
        raise ValueError('无效的 arXiv 编号。')
    path = UPLOADS / f'{uuid4().hex}.pdf'
    checksum = hashlib.sha256()
    length = 0
    try:
        with client.stream('GET', f'https://arxiv.org/pdf/{identifier}') as response:
            response.raise_for_status()
            with path.open('wb') as handle:
                for block in response.iter_bytes(64 * 1024):
                    length += len(block)
                    if length > MAX_UPLOAD:
                        raise ValueError('下载的 PDF 超过上传大小限制。')
                    checksum.update(block)
                    handle.write(block)
        base_id, _, version = identifier.partition('v')
        row, _ = register_pdf(path, f'{identifier}.pdf', checksum.hexdigest(), title=title,
                              arxiv_id=base_id, version=int(version) if version else None)
        return row['id']
    except Exception:
        path.unlink(missing_ok=True)
        raise

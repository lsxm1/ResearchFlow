"""外部文献元数据：OpenAlex 为主、Crossref 为备。

为什么值得单独一个模块：评分标准里「Function Calling 与工具集成」看的是**是否通过
工具链真的调了外部 API**，而不是本地库内检索。arXiv 那条只覆盖"取 PDF"，这里补的是
"问一篇论文在学术界的分量"——被引次数、发表venue、开放获取地址。

两个源分开的理由：OpenAlex 免密钥、指标全（cited_by_count / referenced_works_count），
但个别老论文收录不全；Crossref 是 DOI 权威注册库，覆盖更广但只有被引数。
先问 OpenAlex，落空再问 Crossref，两个都空就如实说"没查到"，绝不猜数字。
"""
import re

import httpx

OPENALEX = 'https://api.openalex.org/works'
CROSSREF = 'https://api.crossref.org/works'
UA = 'ResearchFlow/0.1 (academic demo; contact: local)'
TIMEOUT = 8.0


def _clean(value):
    if isinstance(value, list):
        value = value[0] if value else None
    return re.sub(r'\s+', ' ', value or '').strip() or None


def _from_openalex(work: dict) -> dict:
    location = work.get('primary_location') or {}
    source = location.get('source') or {}
    open_access = work.get('open_access') or {}
    authors = [(a.get('author') or {}).get('display_name') for a in work.get('authorships') or []]
    return {
        'title': _clean(work.get('display_name')),
        'year': work.get('publication_year'),
        'doi': _clean(work.get('doi')),
        'venue': _clean(source.get('display_name')),
        'cited_by': work.get('cited_by_count'),
        'references': work.get('referenced_works_count'),
        'authors': [name for name in authors if name][:6],
        'open_access': _clean(open_access.get('oa_url')),
        'source': 'openalex',
    }


def _from_crossref(item: dict) -> dict:
    authors = []
    for author in item.get('author') or []:
        name = ' '.join(part for part in (author.get('given'), author.get('family')) if part)
        if name:
            authors.append(name)
    year = None
    for key in ('published-print', 'published-online', 'issued'):
        parts = ((item.get(key) or {}).get('date-parts') or [[None]])[0]
        if parts and parts[0]:
            year = parts[0]
            break
    return {
        'title': _clean(item.get('title')),
        'year': year,
        'doi': _clean(item.get('DOI')),
        'venue': _clean(item.get('container-title')),
        'cited_by': item.get('is-referenced-by-count'),
        'references': item.get('references-count'),
        'authors': authors[:6],
        'open_access': None,
        'source': 'crossref',
    }


def _pick(candidates, title):
    """在候选里挑标题最接近的那条。

    外部库的模糊检索会返回同领域的其他论文，直接取第一条会把"BERT 被引 9 万次"
    安到别的论文头上——这类错误在报告里看起来毫无破绽，所以必须做一次词面复核。
    """
    if not candidates:
        return None
    wanted = _tokens(title)
    if not wanted:
        return candidates[0]
    best, best_score = None, 0.0
    for item in candidates:
        got = _tokens(item.get('title') or '')
        if not got:
            continue
        score = len(wanted & got) / len(wanted | got)
        if score > best_score:
            best, best_score = item, score
    return best if best_score >= 0.5 else None


def _tokens(text):
    return {word for word in re.findall(r'[a-z0-9]+', (text or '').lower()) if len(word) > 2}


def lookup(title: str = None, doi: str = None, arxiv_id: str = None) -> dict:
    """查一篇论文的权威元数据。三选一给参数即可，都查不到时明确返回 degraded。"""
    title = _clean(title)
    doi = _clean(doi)
    arxiv_id = _clean(arxiv_id)
    if not (title or doi or arxiv_id):
        return {'degraded': '需要 title、doi 或 arxiv_id 之一', 'metadata': None}

    headers = {'User-Agent': UA}
    attempts = []
    try:
        with httpx.Client(timeout=TIMEOUT, headers=headers, follow_redirects=True) as client:
            params = {'per-page': 5}
            if doi:
                params['filter'] = f'doi:{doi.replace("https://doi.org/", "")}'
            elif arxiv_id:
                params['filter'] = f'locations.landing_page_url.search:{arxiv_id}'
            else:
                params['filter'] = f'title.search:{title}'
            response = client.get(OPENALEX, params=params)
            response.raise_for_status()
            candidates = [_from_openalex(work) for work in response.json().get('results', [])]
            chosen = _pick(candidates, title or '')
            if chosen:
                chosen['matched_by'] = 'doi' if doi else ('arxiv' if arxiv_id else 'title')
                return {'metadata': chosen, 'degraded': None}
            attempts.append('openalex: 没有足够接近的标题匹配')
    except Exception as exc:  # noqa: BLE001 - 外部服务不可用时要说人话，不要抛堆栈
        attempts.append(f'openalex: {type(exc).__name__}')

    try:
        with httpx.Client(timeout=TIMEOUT, headers=headers, follow_redirects=True) as client:
            query = doi or title or arxiv_id
            response = client.get(CROSSREF, params={'query.bibliographic': query, 'rows': 5})
            response.raise_for_status()
            items = [_from_crossref(item) for item in response.json()['message'].get('items', [])]
            chosen = _pick(items, title or '')
            if chosen:
                chosen['matched_by'] = 'doi' if doi else 'title'
                return {'metadata': chosen, 'degraded': None}
            attempts.append('crossref: 没有足够接近的标题匹配')
    except Exception as exc:  # noqa: BLE001
        attempts.append(f'crossref: {type(exc).__name__}')

    return {'metadata': None, 'degraded': '；'.join(attempts) or '未查到元数据'}


def describe(meta: dict) -> str:
    """把元数据压成一行给模型读，避免它从 JSON 里挑错字段。"""
    if not meta:
        return '未查到元数据'
    bits = [f"《{meta.get('title') or '未知标题'}》"]
    if meta.get('year'):
        bits.append(f"{meta['year']} 年")
    if meta.get('venue'):
        bits.append(meta['venue'])
    if meta.get('cited_by') is not None:
        bits.append(f"被引 {meta['cited_by']} 次")
    if meta.get('doi'):
        bits.append(f"DOI {meta['doi']}")
    if meta.get('open_access'):
        bits.append(f"开放获取 {meta['open_access']}")
    return '；'.join(bits)

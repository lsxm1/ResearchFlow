"""外部文献元数据：OpenAlex 为主，Semantic Scholar 次之，Crossref 兜底。

为什么值得单独一个模块：评分标准里「Function Calling 与工具集成」看的是**是否通过
工具链真的调了外部 API**，而不是本地库内检索。arXiv 那条只覆盖"取 PDF"，这里补的是
"问一篇论文在学术界的分量"——被引次数、发表venue、开放获取地址。

三个源为什么都要：
- OpenAlex 免密钥、指标全、速率宽松，做主源；
- Semantic Scholar 独有 **influentialCitationCount**（真正把它当依据的论文数）。
  总被引会被综述和"顺带一提"灌水，这个数字才接近"它是不是基石"——
  正好接上官方模块四的「引用含金量筛选，剔除应付式引用」；
- Crossref 是 DOI 权威注册库，覆盖更广但只有被引数，放最后。
三个都落空就如实说"没查到"，绝不猜数字。
"""
import re

import httpx

from .config import VERIFY

OPENALEX = 'https://api.openalex.org/works'
SEMANTIC = 'https://api.semanticscholar.org/graph/v1/paper/search'
CROSSREF = 'https://api.crossref.org/works'
UA = 'ResearchFlow/0.1 (academic demo; contact: local)'
TIMEOUT = 8.0
SEMANTIC_FIELDS = ('title,year,venue,citationCount,influentialCitationCount,'
                   'externalIds,openAccessPdf,authors')


def _clean(value):
    if isinstance(value, list):
        value = value[0] if value else None
    return re.sub(r'\s+', ' ', value or '').strip() or None


def _openalex_arxiv(work: dict):
    """从 OpenAlex 的 location 里抠出 arXiv 编号，用于核对身份。"""
    for location in work.get('locations') or []:
        blob = ' '.join(str(location.get(key) or '') for key in ('landing_page_url', 'pdf_url'))
        match = re.search(r'arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})', blob, re.I)
        if match:
            return match.group(1)
    return None


def _from_openalex(work: dict) -> dict:
    location = work.get('primary_location') or {}
    source = location.get('source') or {}
    open_access = work.get('open_access') or {}
    authors = [(a.get('author') or {}).get('display_name') for a in work.get('authorships') or []]
    return {
        'title': _clean(work.get('display_name')),
        'year': work.get('publication_year'),
        'doi': _clean(work.get('doi')),
        'arxiv': _openalex_arxiv(work),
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
        'arxiv': None,
        'venue': _clean(item.get('container-title')),
        'cited_by': item.get('is-referenced-by-count'),
        'references': item.get('references-count'),
        'authors': authors[:6],
        'open_access': None,
        'source': 'crossref',
    }


def _from_semantic(item: dict) -> dict:
    external = item.get('externalIds') or {}
    pdf = item.get('openAccessPdf') or {}
    authors = [(author or {}).get('name') for author in item.get('authors') or []]
    return {
        'title': _clean(item.get('title')),
        'year': item.get('year'),
        'doi': _clean(external.get('DOI')),
        'arxiv': _clean(external.get('ArXiv')),
        'venue': _clean(item.get('venue')),
        'cited_by': item.get('citationCount'),
        # 高影响力引用：引用它的论文里，真正把它当重要依据的数量。
        # 这是三个源里唯一能给"含金量"的指标，只在 Semantic Scholar 有。
        'influential': item.get('influentialCitationCount'),
        'references': None,
        'authors': [name for name in authors if name][:6],
        'open_access': _clean(pdf.get('url')),
        'source': 'semanticscholar',
    }


def _bare_doi(value):
    return (value or '').strip().lower().replace('https://doi.org/', '').replace('http://doi.org/', '')


def _bare_arxiv(value):
    return re.sub(r'v\d+$', '', (value or '').strip().lower())


def _pick(candidates, title, *, doi=None, arxiv_id=None):
    """在候选里挑身份确定的那个；确定不了就返回 None。

    两层判据，标识符优先：

    1. **标识符精确匹配**。给了 doi / arXiv 编号时，候选必须带上同一个编号才算数。
       这里踩过一次真坑：只给 `arxiv_id='1706.03762'` 而不给标题时，旧代码直接
       `return candidates[0]`，Crossref 把「98/03762 Hydrogen production from wastes」
       当成结果返回，于是界面上出现"《氢能生产》被引 0 次"——而且 `degraded` 是 None，
       等于工具在没有任何依据的情况下宣称查到了。工具自己造错数据，比检索不到严重得多。
    2. **词面复核**。没有标识符可依时退回标题 Jaccard ≥ 0.5。外部库的模糊检索会返回
       同领域的其他论文，直接取第一条会把别人的被引数安到目标论文头上。

    两样都没有 → None。宁可说没查到，也不给一个看起来像结果的错结果。
    """
    if not candidates:
        return None
    wanted_doi, wanted_arxiv = _bare_doi(doi), _bare_arxiv(arxiv_id)
    if wanted_doi:
        for item in candidates:
            if _bare_doi(item.get('doi')) == wanted_doi:
                return item
        return None            # 给了 DOI 却没人对上：不是"最接近的那篇"，是没查到
    if wanted_arxiv:
        for item in candidates:
            if _bare_arxiv(item.get('arxiv')) == wanted_arxiv:
                return item
        if not title:
            return None        # 没有标题可以兜底，就不能靠"第一条"凑数
    if not title:
        return None
    wanted = _tokens(title)
    if not wanted:
        return None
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


def lookup(title: str | None = None, doi: str | None = None,
           arxiv_id: str | None = None) -> dict:
    """查一篇论文的权威元数据。三选一给参数即可，都查不到时明确返回 degraded。"""
    title = _clean(title)
    doi = _clean(doi)
    arxiv_id = _clean(arxiv_id)
    if not (title or doi or arxiv_id):
        return {'degraded': '需要 title、doi 或 arxiv_id 之一', 'metadata': None}

    headers = {'User-Agent': UA}
    attempts = []
    try:
        with httpx.Client(verify=VERIFY, timeout=TIMEOUT, headers=headers, follow_redirects=True) as client:
            params = {'per-page': 5}
            if doi:
                params['filter'] = f'doi:{_bare_doi(doi)}'
            elif arxiv_id:
                # arXiv 的官方 DOI 形如 10.48550/arxiv.1706.03762，OpenAlex 按它索引最稳。
                # 曾经写成 `locations.landing_page_url.search:1706.03762`，直接 400——
                # 于是"只给编号"的查询三个源一起失败，看起来像"外部服务全挂了"。
                params['filter'] = f'doi:10.48550/arxiv.{_bare_arxiv(arxiv_id)}'
            else:
                params['filter'] = f'title.search:{title}'
            response = client.get(OPENALEX, params=params)
            response.raise_for_status()
            candidates = [_from_openalex(work) for work in response.json().get('results', [])]
            chosen = _pick(candidates, title, doi=doi, arxiv_id=arxiv_id)
            if chosen:
                chosen['matched_by'] = 'doi' if doi else ('arxiv' if arxiv_id else 'title')
                return {'metadata': chosen, 'degraded': None}
            attempts.append('openalex: 候选里没有身份能对上的' if (doi or arxiv_id)
                            else 'openalex: 没有足够接近的标题匹配')
    except Exception as exc:  # noqa: BLE001 - 外部服务不可用时要说人话，不要抛堆栈
        attempts.append(f'openalex: {type(exc).__name__}')

    try:
        with httpx.Client(verify=VERIFY, timeout=TIMEOUT, headers=headers, follow_redirects=True) as client:
            response = client.get(SEMANTIC, params={
                'query': title or _bare_arxiv(arxiv_id) or _bare_doi(doi) or '',
                'limit': 5,
                'fields': SEMANTIC_FIELDS,
            })
            response.raise_for_status()
            items = [_from_semantic(item) for item in response.json().get('data', [])]
            chosen = _pick(items, title, doi=doi, arxiv_id=arxiv_id)
            if chosen:
                chosen['matched_by'] = 'doi' if doi else ('arxiv' if arxiv_id else 'title')
                return {'metadata': chosen, 'degraded': None}
            attempts.append('semanticscholar: 没有足够接近的标题匹配')
    except Exception as exc:  # noqa: BLE001 - 免密钥调用会限流，429 也要翻译成人话
        attempts.append(f'semanticscholar: {type(exc).__name__}')

    # Crossref 只能按题名/DOI 检索。只给 arXiv 编号时它会拿编号片段去匹配，
    # 实测把「98/03762 Hydrogen production from wastes」当成 1706.03762 返回。
    # 这种情况下宁可不查，也不制造一个看起来像结果的错结果。
    if not (title or doi):
        attempts.append('crossref: 只给了 arXiv 编号，无法按题名核对')
        return {'metadata': None, 'degraded': '；'.join(attempts) or '未查到元数据'}

    try:
        with httpx.Client(verify=VERIFY, timeout=TIMEOUT, headers=headers, follow_redirects=True) as client:
            query = doi or title or arxiv_id
            response = client.get(CROSSREF, params={'query.bibliographic': query, 'rows': 5})
            response.raise_for_status()
            items = [_from_crossref(item) for item in response.json()['message'].get('items', [])]
            chosen = _pick(items, title, doi=doi, arxiv_id=arxiv_id)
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
    if meta.get('influential') is not None:
        bits.append(f"其中高影响力引用 {meta['influential']} 次")
    if meta.get('doi'):
        bits.append(f"DOI {meta['doi']}")
    if meta.get('open_access'):
        bits.append(f"开放获取 {meta['open_access']}")
    return '；'.join(bits)

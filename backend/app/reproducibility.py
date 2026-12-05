# -*- coding: utf-8 -*-
"""代码复现性：论文宣称的官方实现到底有没有、是不是它自己。

官方在「技术方案与 RAG 创新」这一栏的括号里写的是「版本差异对比（**GitHub 代码
复现性**）」。前半句我们做的是论文正文的 v1/v7 句子级差异，后半句是这一块 ——
一篇论文的"版本"不只有 PDF：代码仓库的提交也在变。

**这一块最容易做假。** 搜到一个 github.com 链接就标"代码可用"，等于什么都没做：
那个链接可能是被引论文的、可能是第三方的复现（复现别人的结果 ≠ 这篇能复现）、
可能是已经 404 的。所以这里只认三种能被核对的事实：

1. **链接出现在这篇论文自己的正文/脚注里**（不是参考文献区里别人的仓库）；
2. **仓库真的存在**（GitHub API 返回 200，且不是 archived 的空壳）；
3. **仓库自己说是这篇的实现**（描述或 README 里出现论文标题，或 arXiv 编号）。

三条齐了才给 ``official``。只有链接存在、证明不了归属的，给 ``likely``；
论文说"代码将公开"但没链接的，给 ``promised``；链接有但请求失败/断网的，
给 ``unverified`` —— 断网不等于没有代码，也不等于有，这一条尤其不能含糊。

**断网必须退化而不是假装。** 答辩现场可能没有外网，这时 ``probe`` 会失败，
评估结果如实写"没能核验"，UI 上也是灰的。羞于说"没查到"，比说错强。
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from .db import connect

# github.com/owner/repo，允许结尾带 .git、路径、#readme。要排除 badges / actions /
# sponsors 这类不是仓库的路径，否则 shields.io 之类的徽章会被当成代码仓库。
REPO = re.compile(r'https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)', re.I)
NOT_REPO = {
    'features', 'topics', 'collections', 'trending', 'sponsors', 'about', 'pricing',
    'login', 'join', 'settings', 'marketplace', 'apps', 'site', 'security', 'enterprise',
    'readme', 'license', 'releases', 'issues', 'pulls', 'actions', 'wiki', 'orgs', 'users',
}
# 论文里"我们有代码"的措辞。和"我们打算公开"必须分开：后者是承诺，不是事实。
# 作者在说"我们的代码"。没有这层判断，论文正文里提到的依赖仓库（apex、coref 之类）
# 会被当成它的官方实现，最后得出"这篇论文有代码、可复现"的错误结论。
SELF_CLAIM = re.compile(
    r'\bour\s+(?:code|implementation|model|models|repository)\b'
    r'|\bwe\s+(?:release|open[- ]source|make\s+(?:our\s+)?code)\b'
    r'|\b(?:code|implementation)\b[^.]{0,60}\bby\s+the\s+authors\b', re.I)
AVAILABLE = re.compile(
    r'(?:code|implementation|source\s+code|models?)\s+(?:is|are|will\s+be|can\s+be)\s+'
    r'(?:publicly\s+)?(?:available|released|open[- ]sourced)', re.I)
PROMISE = re.compile(r'(?:will|plan\s+to|intend\s+to)\s+(?:be\s+)?(?:release|open[- ]source|publish)', re.I)
# 参考文献区出现的仓库不算"这篇论文的实现"。books 用 kind 过滤，但页文本里也要挡一道。
REFERENCE_HINT = re.compile(r'^\s*\[\d+\]', re.M)

API = 'https://api.github.com/repos/{owner}/{repo}'
CACHE_SECONDS = 6 * 3600


def _timeout():
    raw = (os.getenv('RF_GITHUB_TIMEOUT') or '').strip()
    return float(raw) if raw.replace('.', '').isdigit() else 6.0


def links(text, page=None):
    """从一段正文里抽仓库地址。返回 [{owner, repo, url, page, context}]。"""
    found = []
    for match in REPO.finditer(text or ''):
        owner, repo = match[1], match[2]
        repo = re.sub(r'\.git$', '', repo).rstrip('.,);]')
        if owner.casefold() in NOT_REPO or repo.casefold() in NOT_REPO:
            continue
        # 上下文取到句号为止，够人判断"这句是在说自己的代码还是别人的"。
        start = max(0, match.start() - 160)
        window = text[start:match.end() + 160]
        context = re.sub(r'\s+', ' ', window).strip()
        found.append({'owner': owner, 'repo': repo,
                      'url': f'https://github.com/{owner}/{repo}', 'page': page,
                      'context': context, 'self_claimed': bool(SELF_CLAIM.search(context))})
    return found


def scan(doc_id):
    """扫一篇论文的全部页面，把仓库链接与"有代码"的措辞找出来，并排除参考文献区。"""
    with connect() as con:
        rows = con.execute('SELECT page,text FROM pages WHERE document_id=? ORDER BY page',
                           (doc_id,)).fetchall()
    hits, stated, promised = [], [], []
    for row in rows:
        text = row['text'] or ''
        # 参考文献区整页跳过：那里的 github 链接是别人的仓库。
        if REFERENCE_HINT.search(text) and text.count('[') > 8:
            continue
        for item in links(text, row['page']):
            hits.append(item)
        for match in AVAILABLE.finditer(text):
            stated.append({'page': row['page'], 'quote': _sentence(text, match.start())})
        for match in PROMISE.finditer(text):
            # "will be released" 同时命中 AVAILABLE 时，按承诺处理 —— 承诺不能当事实。
            promised.append({'page': row['page'], 'quote': _sentence(text, match.start())})
    # 已经发布的事实优先：同一页里既有"available"又有"will be"，看具体句子。
    stated = [item for item in stated if not PROMISE.search(item['quote'])]
    seen, unique = set(), []
    for item in hits:
        key = (item['owner'].casefold(), item['repo'].casefold())
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return {'repos': unique, 'stated': stated, 'promised': promised}


def _sentence(text, index):
    start = max(0, text.rfind('.', 0, index) + 1)
    end = text.find('.', index)
    return re.sub(r'\s+', ' ', text[start:(end + 1) if end != -1 else index + 200]).strip()


_cache: dict[str, tuple] = {}


def probe(owner, repo):
    """查 GitHub 上这个仓库的真实状态。失败一律返回 ok=False，不编造。"""
    key = f'{owner}/{repo}'.casefold()
    cached = _cache.get(key)
    if cached and time.time() - cached[0] < CACHE_SECONDS:
        return cached[1]
    request = urllib.request.Request(
        API.format(owner=owner, repo=repo),
        headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'ResearchFlow/1.0'})
    token = os.getenv('RF_GITHUB_TOKEN', '').strip()
    if token:
        request.add_header('Authorization', f'Bearer {token}')
    try:
        with urllib.request.urlopen(request, timeout=_timeout()) as response:
            data = json.loads(response.read().decode('utf-8'))
        result = {'ok': True, 'full_name': data.get('full_name'), 'stars': data.get('stargazers_count'),
                  'forks': data.get('forks_count'), 'pushed_at': data.get('pushed_at'),
                  'created_at': data.get('created_at'), 'description': data.get('description') or '',
                  'archived': bool(data.get('archived')), 'language': data.get('language'),
                  'license': (data.get('license') or {}).get('spdx_id')}
    except urllib.error.HTTPError as exc:
        result = {'ok': False, 'status': exc.code,
                  'error': '仓库不存在或已私有' if exc.code == 404 else f'GitHub 返回 {exc.code}'}
    except Exception as exc:  # noqa: BLE001 - 断网、超时、DNS 全归这一类
        result = {'ok': False, 'status': None, 'error': f'无法访问 GitHub：{exc.__class__.__name__}'}
    _cache[key] = (time.time(), result)
    return result


def _claims_itself(info, title, arxiv_id):
    """仓库自己说是这篇论文的实现吗？标题整体出现，或 arXiv 编号出现。"""
    text = ' '.join(filter(None, [info.get('description') or '']))
    wanted = re.sub(r'\s+', ' ', (title or '')).strip().casefold()
    if arxiv_id and arxiv_id.casefold() in text.casefold():
        return True
    # 标题常常被压缩成"Attention Is All You Need"这种长度，整串比对不会误伤。
    return bool(wanted) and wanted in text.casefold()


def assess(doc_id, title=None, arxiv_id=None, probe_network=True):
    """给一篇论文一个可复现性结论。

    ``probe_network=False`` 用于测试与断网演示：只做文本侧判断，不发起请求。
    """
    with connect() as con:
        row = con.execute('SELECT title,arxiv_id FROM documents WHERE id=?', (doc_id,)).fetchone()
    if row is not None:
        title = title or row['title']
        arxiv_id = arxiv_id or row['arxiv_id']
    found = scan(doc_id)
    repos = []
    for item in found['repos'][:5]:
        info = probe(item['owner'], item['repo']) if probe_network else \
            {'ok': False, 'status': None, 'error': '未联网核验'}
        # 仓库自述是主证据，正文措辞是辅证。反过来的话会失效：PDF 抽取常把脚注
        # 文字吃掉，Longformer 的脚注只剩 "1https://github.com/allenai/longformer"，
        # 没有"我们的代码"字样，但它确实就是官方实现。
        described = info['ok'] and _claims_itself(info, title, arxiv_id)
        if not info['ok']:
            state = 'unverified'
        elif described and not info['archived']:
            state = 'official'
        elif info['archived']:
            state = 'archived'
        elif item['self_claimed']:
            state = 'likely'
        else:
            # 正文提到、自述不吻合、也不是作者语气：依赖或对照组的仓库。
            state = 'third_party'
        repos.append({**item, **{k: v for k, v in info.items() if k != 'ok'},
                      'reachable': info['ok'], 'state': state,
                      'claims_paper': described, 'authored': item['self_claimed']})

    own = [item for item in repos if item['state'] != 'third_party']
    official = any(item['state'] == 'official' for item in own)
    if official:
        verdict = 'official'
        why = ('作者在正文里给出了仓库链接，仓库存在且自述里出现论文标题或 arXiv 编号。'
               '注意：第三方复现仓库同样会写论文标题，这一条以"作者自己给的链接"为前提。')
    elif any(item['state'] == 'likely' for item in own):
        verdict = 'likely'
        why = ('作者在正文里给出了仓库链接且仓库存在，但仓库自述里没有出现论文标题或'
               'arXiv 编号，无法确认是官方实现，也可能是别人的复现。')
    elif repos and not own:
        verdict = 'silent'
        why = ('正文里出现的仓库都不是作者自己的实现（是依赖或对照组的仓库），'
               '这篇论文本身没有给出可核对的代码地址。')
    elif own:
        verdict = 'unverified'
        why = '正文里有仓库链接，但本次没能访问 GitHub 核验；断网不代表没有代码。'
    elif found['stated']:
        verdict = 'promised'
        why = '正文声称代码可用，但没有给出可核对的仓库链接。'
    elif found['promised']:
        verdict = 'promised'
        why = '正文只承诺之后会公开代码，没有当前可用的链接。'
    else:
        verdict = 'silent'
        why = '正文里既没有代码链接，也没有"代码可获取"的声明；这既不能证明不能复现，也不能证明能。'
    return {'document_id': doc_id, 'title': title, 'arxiv_id': arxiv_id,
            'verdict': verdict, 'why': why, 'repos': repos,
            'stated': found['stated'][:4], 'promised': found['promised'][:4],
            'network': probe_network}


def compare_versions(old_id, new_id, **kwargs):
    """跨版本看"是否公开代码"这件事有没有变化。

    这是把两件事接上的地方：v1 写"代码将公开"、v7 给出了仓库 —— 这本身就是一次
    有意义的版本差异，而且比正文改几个字更能说明这篇论文成熟了。
    """
    old, new = assess(old_id, **kwargs), assess(new_id, **kwargs)
    order = ['silent', 'promised', 'unverified', 'likely', 'official']
    moved = order.index(new['verdict']) - order.index(old['verdict'])
    return {'old': old, 'new': new, 'moved': moved,
            'changed': old['verdict'] != new['verdict']}

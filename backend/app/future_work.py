# -*- coding: utf-8 -*-
"""Future Work 创见：提炼、跨论文去重、以及"是否已被后续论文解决"的判定。

官方模块五的原话是「自动提炼**去重**的 Future Work 创见」「结合时间线自动排除
已被后续论文解决的旧 idea」。这句话里有两个动作，缺一个都不算做到：

1. **去重** —— 同一篇论文的 v1/v7 会各说一遍同一件事，库里 20 篇论文也常指向
   同一个方向。不去重，面板上就是一堆重复句；
2. **随时间去重（时间线消歧）** —— 一条 idea 如果在 2021 年被某篇论文做掉了，
   它在 2017 年的提出者那里就已经不是"待办"了。要把这种旧 idea 挑出来放到
   "已被解决"里，而不是继续留在"未来工作"里。

判定必须能被反驳，所以这里的每一条结论都挂着两段原文：

- 提出者那句（哪篇、第几页）；
- 声称做掉了它的那句（哪篇、第几页、与提出句共用了哪几个词）。

**判不了的就说判不了。** 三种状态分开存，不许合并：

- ``solved``   更晚的论文引用了提出者，且正文里有一句"我们把它做了"，而且之后
              再没有论文把它列为未来工作；
- ``open``     更晚的论文（引用过）里仍然把它列为未来工作 —— 这是"还开放"的
              直接证据，比"没找到解决证据"强；
- ``unchecked`` 时序不可用（没有 arXiv 编号），或库里根本没有更晚且引用它的论文，
              或更晚的论文正文里找不到对应成果句。附上"查过哪几篇"，让人知道
              这不是没查。

为什么是词面判据而不是让模型判：模型判"解决了"无法核对，一句漂亮的
"已被 BERT 解决"就能骗过所有人。词面判据弱，但它的错法是可见的 —— 共用词
和原句都摊在面板上，评委能自己推翻。宁可查出 3 条真、错 1 条，也不要 4 条
都查不出真假。
"""
import re

from .db import connect
from .documents import words
from . import lineage

# 时间线只能来自 arXiv 编号：documents.created_at 是上传时间，不是发表时间，
# 拿它排序会把 2017 年的论文排到 2024 年上传之后。宁可没有，不能错。
ARXIV_NEW = re.compile(r'(\d{2})(\d{2})\.\d{4,5}')
ARXIV_OLD = re.compile(r'[a-z-]+/(\d{2})(\d{2})\d{3}')

# 一句话在说自己做了什么（而不是打算做什么）才可能构成"已解决"证据。
CLAIM = re.compile(
    r'\bwe\s+(?:propose|present|introduce|show|demonstrate|find|found|develop|design|apply|'
    r'extend|address|tackle|solve|achieve|improve|explore|investigate|observe|report|'
    r'build|train|validate|confirm)\b'
    r'|\bour (?:method|model|approach|framework|results?|analysis)\b'
    r'|\bthis (?:paper|work)\b', re.I)

# 这些句子是在许愿，不是在交作业，不能当成"做掉了"的证据。
PLAN = re.compile(r'\b(?:we|i)\s+(?:plan|intend|hope|expect|leave)\b|\bfuture (?:work|research|study|direction)\b'
                  r'|\bremains? (?:open|unclear|unresolved)\b|\bopen (?:question|problem|issue)\b', re.I)

# 功能词 + 学术套话。它们在任何两句同领域的英文里都会重合，留着只会制造假匹配。
STOP = set('''
about above after again against all also although among another any are because been before being
below between both but can could did does doing down during each either else even every few for
from further had has have having here how however into its itself just like made make makes many
may might more most much must neither never none nor not now off once only onto other our ours out
over own per put rather same shall she should since some such than that the their them then there
these they this those though through thus too under until upon very was were what when where which
while who whom why will with within without would you your
model models method methods approach approaches paper papers work works task tasks data dataset
datasets result results performance training train trained test tests testing experiment experiments
experimental study studies analysis analyses problem problems issue issues direction directions
future propose proposed proposes present presented introduce introduced show shown shows demonstrate
demonstrates develop developed design designed apply applied extend extended address tackle solve
achieve achieve improved improve improvement improvements new novel different large small better best
good great significant significantly importantly finally moreover furthermore therefore thus overall
first second third next recent recently current currently existing previous prior based using used use
uses also additional additionally similar various several multiple general specific particular
'''.split())

ACRONYM = re.compile(r'\b([A-Z][A-Z0-9]{1,7})\b')


def timeline(arxiv_id):
    """把 arXiv 编号换成可比的年月。取不到就返回 None，不许猜。"""
    text = (arxiv_id or '').strip()
    for pattern in (ARXIV_NEW, ARXIV_OLD):
        match = pattern.search(text)
        if not match:
            continue
        year, month = int(match[1]), int(match[2])
        if 1 <= month <= 12:
            return {'label': f'{2000 + year}-{month:02d}', 'key': (2000 + year) * 12 + month}
    return None


def terms(text):
    """句子的"信息词"集合：去掉功能词与学术套话后的实词 + 缩写 + 中文二元组。

    缩写（BERT/GPT/ViT）是最有区分度的词，但 words() 会把它变成小写普通词，
    所以先在原串上单独捞一遍。

    行末断字必须先拼回去：PDF 把 "especially" 断成 "espe- cially"，不拼的话
    会得到两个只在这一篇里出现的"稀有词"，反而被判成最有区分度的证据 ——
    错的方向刚好相反。
    """
    text = re.sub(r'(\w)-\s+(\w)', r'\1\2', text or '')
    found = {token.casefold() for token in ACRONYM.findall(text)}
    tokens = words(text)
    for token in tokens:
        if len(token) >= 4 and token not in STOP:
            found.add(token)
    # 中文按二元组取词：words() 把中文切成单字，单字重合太多，二元组才有区分度。
    han = [token for token in tokens if '\u4e00' <= token <= '\u9fff']
    found.update(''.join(pair) for pair in zip(han, han[1:]))
    return found


def _jaccard(left, right):
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


_pool_cache: dict[str, list] = {}


def _sentence_pool(doc_id):
    """某篇论文的正文句子池（排除参考文献/页脚），供"成果句"搜索用。"""
    if doc_id in _pool_cache:
        return _pool_cache[doc_id]
    with connect() as con:
        rows = con.execute(
            "SELECT page, section, text FROM chunks WHERE document_id=? "
            "AND COALESCE(kind,'paragraph') NOT IN ('reference','footer','title') ORDER BY page",
            (doc_id,)).fetchall()
    pool = []
    for row in rows:
        for sentence in lineage.sentences(row['text']):
            if not 40 <= len(sentence) <= 420:
                continue
            pool.append({'page': row['page'], 'section': row['section'],
                         'text': re.sub(r'\s+', ' ', sentence).strip()})
    _pool_cache[doc_id] = pool
    return pool


def reset_cache():
    _pool_cache.clear()
    _df_cache.clear()


_df_cache: dict[str, dict] = {}


def _sentence_df(doc_id):
    """一篇论文里每个词出现过多少句。区分"这领域的词"与"这句话在说的事"。"""
    if doc_id in _df_cache:
        return _df_cache[doc_id]
    counts, total = {}, 0
    for item in _sentence_pool(doc_id):
        total += 1
        for term in terms(item['text']):
            counts[term] = counts.get(term, 0) + 1
    _df_cache[doc_id] = {'counts': counts, 'total': total}
    return _df_cache[doc_id]


def common_terms(doc_ids, ratio=0.04):
    """在给定范围里"到处都是"的词。

    它们是这个领域的常用词汇，不是"这件事被做掉了"的证据。实测：拿
    {"attention", "transformer"} 去 BERT 里找，会命中"we denote the number of
    layers as L, the hidden size as H"这种记号约定句，把 Transformer 的每条
    未来工作都判成"已被 BERT 解决"。词越常见，越不能当证据。
    """
    counts, total = {}, 0
    for doc_id in doc_ids:
        stats = _sentence_df(doc_id)
        total += stats['total']
        for term, count in stats['counts'].items():
            counts[term] = counts.get(term, 0) + count
    if not total:
        return set()
    # 绝对次数下限也留着：库里只有两三篇时，一个词出现两次就会超过 4%，
    # 但两次远不足以称"到处都是"。小样本下宁可判得松一点，也不要把证据词误杀。
    return {term for term, count in counts.items() if count > total * ratio and count >= 3}


def phrases(text, common=frozenset()):
    """相邻的信息词二元组。

    单个实词重合太容易撞车：BERT 那句 "We train with batch size of 256 sequences"
    与 "restricted attention for long sequences" 共用 sequences/size 两个词，
    却完全不是同一件事。要求共用词在两边都**成短语地**挨在一起（speech
    recognition / image patches），撞车率立刻掉下来，且解释起来仍然是一句话。
    """
    kept = terms(text) - common
    sequence = [token for token in words(re.sub(r'(\w)-\s+(\w)', r'\1\2', text or '')) if token in kept]
    return {f'{left} {right}' for left, right in zip(sequence, sequence[1:])}


def claims(idea_terms, doc_id, common=frozenset(), limit=2, idea_phrases=frozenset()):
    """在这篇论文正文里找"我们把它做了"的句子。返回带共用词的证据。"""
    hits = []
    for item in _sentence_pool(doc_id):
        if PLAN.search(item['text']) or not CLAIM.search(item['text']):
            continue
        shared = (idea_terms & terms(item['text'])) - common
        if len(shared) < 2:
            continue
        # 两个词重合就要靠"成短语"兜底；三个以上才算够具体。
        met = sorted(idea_phrases & phrases(item['text'], common))
        if len(shared) < 3 and not met:
            continue
        hits.append({**item, 'shared': sorted(shared), 'shared_phrases': met,
                     'weight': len(shared) + 2 * len(met)})
    hits.sort(key=lambda hit: -hit['weight'])
    return hits[:limit]


def _paper_key(doc_id, arxiv_id):
    """同一篇论文的不同版本算同一个提出者 —— 否则 v1/v7 会互相"证明"对方还开放。"""
    return (arxiv_id or '').strip().lower() or doc_id


def ideas_of(doc_id, title, arxiv_id, limit=4):
    """一篇论文自述的未来工作方向，带时间线。

    直接复用 lineage.open_problems：它已经把 future work / remains open / we plan to
    这几类措辞打了分，并且给"this approach"一类指代补了上一句 —— 那句补不回来，
    idea 就是不可判定的（"we plan to investigate this further" 到底指什么）。
    """
    stamp = timeline(arxiv_id)
    found = []
    for item in lineage.open_problems(doc_id, limit=limit):
        found.append({'document_id': doc_id, 'title': title, 'arxiv_id': arxiv_id or '',
                      'page': item['page'], 'quote': item['quote'], 'cue': item['cue'],
                      'section': item['section'], 'terms': terms(item['quote']),
                      'timeline': stamp, 'paper_key': _paper_key(doc_id, arxiv_id)})
    return [item for item in found if len(item['terms']) >= 2]


def _cluster(items):
    """把指向同一件事的 idea 并成一组（联合查找，顺序固定，结果可复现）。"""
    parent = list(range(len(items)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            left, right = items[i]['terms'], items[j]['terms']
            shared = left & right
            if len(shared) >= 2 and _jaccard(left, right) >= 0.5:
                parent[root(j)] = root(i)
    groups = {}
    for index, item in enumerate(items):
        groups.setdefault(root(index), []).append(item)
    return [group for group in groups.values()]


def _verdict(group, citers, common=frozenset()):
    """对一组同义 idea 给出 solved / open / unchecked，以及判定依据。"""
    group = sorted(group, key=lambda item: (item['timeline'] or {}).get('key') or 0)
    head = group[0]
    sources = [{'document_id': item['document_id'], 'title': item['title'], 'page': item['page'],
                'quote': item['quote'], 'arxiv_id': item['arxiv_id'],
                'timeline': (item['timeline'] or {}).get('label')} for item in group]

    if head['timeline'] is None:
        return {'verdict': 'unchecked', 'solved_by': [], 'still_open_in': [], 'examined': [],
                'why': '这篇论文没有 arXiv 编号，取不到发表时间；没有时序就无法判断谁在后，因此不判是否已解决。'}

    # 谁在更晚的时候还把它列为未来工作 —— 这是"仍开放"的直接证据。
    still_open = [{'document_id': item['document_id'], 'title': item['title'], 'page': item['page'],
                   'quote': item['quote'], 'timeline': item['timeline']['label']}
                  for item in group[1:]
                  if item['paper_key'] != head['paper_key']
                  and item['timeline'] and item['timeline']['key'] > head['timeline']['key']]

    # 候选后继：库内引用过提出者、且时间更晚的论文（同版本不算后继）。
    candidates, solved = [], []
    examined = []
    idea_phrases = phrases(head['quote'], common)
    for doc_id, info in citers.get(head['document_id'], {}).items():
        if info['paper_key'] == head['paper_key'] or info['timeline'] is None:
            continue
        if info['timeline']['key'] <= head['timeline']['key']:
            continue
        examined.append({'document_id': doc_id, 'title': info['title'],
                         'timeline': info['timeline']['label']})
        hits = claims(head['terms'], doc_id, common, idea_phrases=idea_phrases)
        if hits:
            candidates.append((info['timeline']['key'], doc_id, info, hits[0]))

    for key, doc_id, info, hit in sorted(candidates, key=lambda item: item[0]):
        # 这篇论文自己也把它列为未来工作 —— 自相矛盾时按"还开放"处理，宁可少判。
        if any(item['paper_key'] == info['paper_key'] for item in group):
            continue
        solved.append({'document_id': doc_id, 'title': info['title'], 'page': hit['page'],
                       'quote': hit['text'], 'timeline': info['timeline']['label'],
                       'shared_terms': hit['shared'], 'shared_phrases': hit['shared_phrases']})

    later_than_solution = [item for item in still_open
                           if not solved or item['timeline'] > solved[0]['timeline']]
    if solved and not later_than_solution:
        return {'verdict': 'solved', 'solved_by': solved, 'still_open_in': still_open,
                'examined': examined,
                'why': f"《{solved[0]['title']}》（{solved[0]['timeline']}）引用了提出者，"
                       f"正文第 {solved[0]['page']} 页有一句直接对应这条方向的成果句；"
                       f"此后再没有论文把它列为未来工作。"}
    if later_than_solution:
        return {'verdict': 'open', 'solved_by': solved,
                'still_open_in': [later_than_solution[0]] + still_open, 'examined': examined,
                'why': f"《{later_than_solution[0]['title']}》"
                       f"（{later_than_solution[0]['timeline']}）自己也把这条列为未来工作，"
                       f"说明到那时它还没被做掉。"}
    if examined:
        names = '、'.join(f"《{item['title']}》（{item['timeline']}）" for item in examined)
        return {'verdict': 'unchecked', 'solved_by': [], 'still_open_in': still_open,
                'examined': examined,
                'why': f'查过 {names}：都引用了提出者，但正文里没有找到对应这条方向的成果句。'
                       f'没有证据不等于没解决，故不判。'}
    return {'verdict': 'unchecked', 'solved_by': [], 'still_open_in': still_open, 'examined': [],
            'why': '库内没有更晚且引用过提出者的论文，无从对照，不判。'}


def citers_from_edges(edges, documents):
    """引用图那侧：把边（source 引用 target）翻成"谁引用了我"。"""
    index = {row['id']: row for row in documents}
    citers = {}
    for edge in edges:
        source, target = edge['source'], edge['target']
        row = index.get(source)
        if source == target or row is None:
            continue
        citers.setdefault(target, {})[source] = {
            'title': row.get('title') or '', 'arxiv_id': row.get('arxiv_id') or '',
            'timeline': timeline(row.get('arxiv_id')),
            'paper_key': _paper_key(source, row.get('arxiv_id')),
        }
    return citers


def citers_from_successors(target_id, successors):
    """脉络那侧：只有 cites_target 明确为 True 的才算后继。

    None 表示"这篇的参考文献区没解析出来"，不是"没引用"。把它放进来，等于用
    解析失败去支撑"没被解决"，方向刚好反了。
    """
    citers = {}
    for item in successors or []:
        if item.get('cites_target') is not True:
            continue
        doc_id = item['document_id']
        citers.setdefault(target_id, {})[doc_id] = {
            'title': item.get('title') or '', 'arxiv_id': item.get('arxiv_id') or '',
            'timeline': timeline(item.get('arxiv_id')),
            'paper_key': _paper_key(doc_id, item.get('arxiv_id')),
        }
    return citers


def build(documents, citers, limit=40):
    """整条装配：提炼 → 跨论文去重 → 时间线消歧 → 判定。

    ``documents``: [{id,title,arxiv_id}]，``citers``: {target_id: {source_id: {title, arxiv_id}}}，
    即"谁引用了我"。图那侧传边，脉络那侧传 successors，两边共用同一套判定。
    """
    index = {}
    for row in documents:
        index[row['id']] = {'title': row.get('title') or '', 'arxiv_id': row.get('arxiv_id') or '',
                            'timeline': timeline(row.get('arxiv_id')),
                            'paper_key': _paper_key(row['id'], row.get('arxiv_id'))}
    items = []
    for row in documents:
        items.extend(ideas_of(row['id'], index[row['id']]['title'], index[row['id']]['arxiv_id']))

    groups = _cluster(items)
    # 面板按"最晚提出时间"倒序：新论文的方向比十年前的旧待办更值得看。
    groups.sort(key=lambda group: -max((item['timeline'] or {}).get('key') or 0 for item in group))

    corpus = [row['id'] for row in documents]
    for target in citers.values():
        corpus.extend(doc_id for doc_id in target if doc_id not in corpus)
    common = common_terms(corpus)

    ideas = []
    for group in groups[:limit]:
        head = min(group, key=lambda item: ((item['timeline'] or {}).get('key') or 0, item['page']))
        judged = _verdict(group, citers, common)
        ideas.append({
            'document_id': head['document_id'], 'title': head['title'], 'page': head['page'],
            'quote': head['quote'], 'cue': head['cue'],
            'timeline': (head['timeline'] or {}).get('label'),
            'terms': sorted(head['terms'])[:10],
            'sources': [{'document_id': item['document_id'], 'title': item['title'],
                         'page': item['page'], 'quote': item['quote'],
                         'arxiv_id': item['arxiv_id'],
                         'timeline': (item['timeline'] or {}).get('label')} for item in group],
            'duplicates': len(group) - 1,
            **judged,
        })
    total = len(items)
    counts = {state: sum(1 for idea in ideas if idea['verdict'] == state)
              for state in ('solved', 'open', 'unchecked')}
    return {
        'ideas': ideas,
        'summary': {'raw': total, 'deduped': len(ideas), 'merged': total - len(ideas), **counts},
        'method': '词面判据 + arXiv 时间线：共用 ≥2 个实词且出现成果句才算"已解决"，'
                  '每条结论都带提出句与成果句原文，可人工推翻。',
    }

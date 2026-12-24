"""图谱指标的外部效度检验：库内指标能不能反映学术界真实地位。

为什么要做这个：评分标准里图谱那 10 分要的是"用图论算法筛选核心文献"，而我们
用的是四中心性互证。问题在于——**这些指标在 20 篇的局部引用图上算出来，
它们真的能代表这些论文在学术界的地位吗？** 如果不能，那"基石"就只是
"在我们这 20 篇里被引得多"，说服力差一个层级。

做法：拿 OpenAlex 的全局被引数（cited_by_count，客观、免密钥、可复现）当外部
基准，算几个库内指标与它的 Spearman 秩相关。谁更接近外部基准，谁就更可信。

必须说清的局限：
- 全局被引会被年份、领域热度、综述性引用拉偏，它不是"重要性"的完美代理；
- 局部图只有 20 个节点，任何相关性的置信区间都很宽；
- 所以这里的结论是"趋势是否一致"，不是"证明谁对"。

跑法：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/evaluate_graph_metrics.py
  ... --refresh      重新拉取外部数据（默认复用 scripts/.cache 下的缓存）
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

import httpx  # noqa: E402
from app import graph_metrics  # noqa: E402
from app.config import VERIFY  # noqa: E402
from app.db import connect, init_db  # noqa: E402

CACHE = ROOT / 'scripts' / '.cache' / 'external_metrics.json'
OPENALEX = 'https://api.openalex.org/works'
UA = 'ResearchFlow/0.1 (academic demo; contact: local)'


def load_corpus():
    init_db()
    with connect() as con:
        rows = con.execute("""SELECT arxiv_id, title, version FROM documents
                              WHERE arxiv_id IS NOT NULL AND archived=0
                                AND status IN ('ready','partial')""").fetchall()
    return [dict(row) for row in rows]


def fetch_for(records, refresh=False):
    cache = {}
    if CACHE.is_file() and not refresh:
        cache = json.loads(CACHE.read_text(encoding='utf-8'))
    missing = [r for r in records if r['arxiv_id'] not in cache]
    if missing:
        print(f'需拉取 {len(missing)} 篇的外部指标')
        with httpx.Client(timeout=25, verify=VERIFY, headers={'User-Agent': UA}) as client:
            for rec in missing:
                ident = rec['arxiv_id']
                try:
                    resp = client.get(OPENALEX, params={'filter': f'doi:10.48550/arxiv.{ident}'})
                    resp.raise_for_status()
                    results = resp.json().get('results') or []
                    if not results:
                        print(f'  {ident}: OpenAlex 无记录')
                        continue
                    work = results[0]
                    cache[ident] = {'cited_by': work.get('cited_by_count'),
                                    'year': work.get('publication_year'),
                                    'title': work.get('display_name')}
                    print(f"  {ident}: 全局被引 {work.get('cited_by_count')}")
                except Exception as exc:  # noqa: BLE001
                    print(f'  {ident}: {type(exc).__name__} {str(exc)[:80]}')
                time.sleep(0.4)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf-8')
    return cache


def spearman(a, b):
    """秩相关。样本小、不假设线性，用它比 Pearson 稳。

    并列值必须取**平均秩**：旧实现按排序位置给并列值发不同名次（1 和 2），
    谁排前面取决于输入顺序——两个相同的入度交换一下位置，系数就会变。
    外部评审构造的 [0,0,2,3] vs [1,2,3,4]/[2,1,3,4] 从 1.0 变成 0.8 就是这么来的。
    """
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        start = 0
        while start < len(order):
            end = start
            while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
                end += 1
            average = (start + end) / 2 + 1
            for position in range(start, end + 1):
                out[order[position]] = average
            start = end + 1
        return out
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    mean_a, mean_b = sum(ra) / n, sum(rb) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in ra) ** 0.5
    var_b = sum((y - mean_b) ** 2 for y in rb) ** 0.5
    return cov / (var_a * var_b) if var_a and var_b else 0.0


def main():
    parser = argparse.ArgumentParser(description='图谱指标外部效度检验')
    parser.add_argument('--refresh', action='store_true', help='重新拉取外部数据')
    args = parser.parse_args()

    records = load_corpus()
    print(f'库内 {len(records)} 篇（含版本重复）')
    external = fetch_for(records, args.refresh)

    # 直接调图谱接口：走和界面完全相同的路径，结论才对得上。
    from app.main import app  # noqa: E402
    from fastapi.testclient import TestClient  # noqa: E402
    with connect() as con:
        ids = [r['id'] for r in con.execute(
            "SELECT id FROM documents WHERE archived=0 AND status IN ('ready','partial')")]
    payload = TestClient(app).post('/api/graph', json={'document_ids': ids}).json()
    nodes = payload.get('nodes') or []

    rows = []
    for node in nodes:
        ident = node.get('arxiv_id')
        ext = external.get(ident) if ident else None
        if not ext or ext.get('cited_by') is None:
            continue
        rows.append({'title': (node.get('title') or '')[:44],
                     'pagerank': node.get('pagerank') or 0.0,
                     'indegree': node.get('in_degree') or 0,
                     'betweenness': node.get('betweenness') or 0.0,
                     'cited_by': ext['cited_by'],
                     'year': ext.get('year')})

    if len(rows) < 5:
        print(f'可用样本只有 {len(rows)} 篇，不足以下结论')
        return 1

    print(f'\n可用样本 {len(rows)} 篇\n')
    header = f"{'文献':<46}{'PageRank':>9}{'入度':>6}{'介数':>8}{'全局被引':>9}"
    print(header)
    print('-' * len(header))
    for row in sorted(rows, key=lambda r: -r['cited_by']):
        print(f"{row['title']:<46}{row['pagerank']:>9.3f}{row['indegree']:>6}"
              f"{row['betweenness']:>8.3f}{row['cited_by']:>9}")

    cited = [r['cited_by'] for r in rows]
    print('\n与全局被引的 Spearman 秩相关：')
    for key, label in (('pagerank', 'PageRank'), ('indegree', '入度（库内被引）'),
                       ('betweenness', '介数')):
        rho = spearman([r[key] for r in rows], cited)
        print(f'  {label:<18} ρ = {rho:+.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

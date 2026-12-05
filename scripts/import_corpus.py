"""批量导入一个研究领域的文献库，用来跑图谱与对照实验。

为什么需要它：官方评分的图谱一项写的是「批量文献（如 **20 篇**）引用拓扑」。库里只有
5 篇时，"基石 vs 边缘衍生"的分层看不出来，加权指标也没法验证好坏——样本太少，
任何指标都能"全部挑中"。所以这一批数据既是展示素材，也是实验前提。

选题为什么是 Transformer 家族：这批论文互相引用密集（BERT 引 Transformer、
Longformer 引 BERT、Reformer 引 Transformer……），图谱才有真实的边；
随便挑 20 篇不相干的论文只会得到 20 个孤立点。

跑法：
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/import_corpus.py
  RF_DATA_DIR=data_test ./.venv/Scripts/python.exe scripts/import_corpus.py --dry-run
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

import httpx  # noqa: E402

from app import arxiv  # noqa: E402
from app.comparison import wait_for_document  # noqa: E402
from app.config import VERIFY  # noqa: E402
from app.db import connect, init_db  # noqa: E402

# 按"这个领域里绕不开的论文"来选，而不是按引用数随便取 20 篇：
# 前 5 篇与库里已有的 Attention/BERT/Longformer 有直接引用关系，后面逐步扩到
# 长上下文、高效注意力、训练技巧三条支线，形成能看出层次的图。
CORPUS = [
    ('1706.03762', 'Attention Is All You Need'),
    ('1810.04805', 'BERT: Pre-training of Deep Bidirectional Transformers'),
    ('2004.05150', 'Longformer: The Long-Document Transformer'),
    ('1801.10198', 'ALBERT: A Lite BERT'),
    ('1907.11692', 'RoBERTa: A Robustly Optimized BERT Pretraining Approach'),
    ('1910.10683', 'Exploring the Limits of Transfer Learning with T5'),
    ('2005.14165', 'Language Models are Few-Shot Learners'),
    ('2001.04451', 'Reformer: The Efficient Transformer'),
    ('2002.05202', 'Funnel-Transformer'),
    ('2104.09864', 'RoFormer: Enhanced Transformer with Rotary Position Embedding'),
    ('2110.07602', 'Fastformer: Additive Attention Can Be All You Need'),
    ('2205.14135', 'FlashAttention: Fast and Memory-Efficient Exact Attention'),
    ('2103.00020', 'Learning Transferable Visual Models From Natural Language Supervision'),
    ('2010.11929', 'An Image is Worth 16x16 Words'),
    ('2106.09685', 'LoRA: Low-Rank Adaptation of Large Language Models'),
    ('1910.01108', 'DistilBERT'),
    ('1607.06450', 'Layer Normalization'),
    ('1409.0473', 'Neural Machine Translation by Jointly Learning to Align and Translate'),
    ('1607.01759', 'Bag of Tricks for Efficient Text Classification'),
    ('2101.03961', 'Switch Transformers'),
]


def existing_ids():
    init_db()
    with connect() as con:
        rows = con.execute('SELECT arxiv_id FROM documents WHERE arxiv_id IS NOT NULL').fetchall()
    return {row['arxiv_id'] for row in rows}


def main():
    parser = argparse.ArgumentParser(description='批量导入领域文献')
    parser.add_argument('--dry-run', action='store_true', help='只打印计划，不下载')
    parser.add_argument('--limit', type=int, default=len(CORPUS), help='最多导入多少篇')
    args = parser.parse_args()

    have = existing_ids()
    plan = [(ident, title) for ident, title in CORPUS if ident not in have][:args.limit]
    print(f'库里已有 {len(have)} 个 arXiv 编号；本次计划导入 {len(plan)} 篇')
    if args.dry_run or not plan:
        for ident, title in plan:
            print(f'  {ident}  {title[:52]}')
        return 0

    ok, failed = [], []
    with httpx.Client(timeout=120, verify=VERIFY, follow_redirects=True) as client:
        for index, (ident, title) in enumerate(plan, 1):
            print(f'[{index}/{len(plan)}] {ident} {title[:40]}', flush=True)
            try:
                doc_id = arxiv.download_pdf(client, ident, title=title)
                row = wait_for_document(doc_id)
                status = row['status']
                print(f'    -> {status}, {row["page_count"]} 页', flush=True)
                if status in ('ready', 'partial'):
                    ok.append((ident, status, row['page_count']))
                else:
                    failed.append((ident, f'解析状态 {status}'))
            except Exception as exc:  # noqa: BLE001 - 单篇失败不该中断整批
                print(f'    !! {type(exc).__name__}: {str(exc)[:120]}', flush=True)
                failed.append((ident, f'{type(exc).__name__}: {str(exc)[:80]}'))
            time.sleep(1)   # arXiv 要求请求间隔，别把它惹急

    print(f'\n成功 {len(ok)} 篇，失败 {len(failed)} 篇')
    for ident, reason in failed:
        print(f'  失败 {ident}: {reason}')
    with connect() as con:
        total = con.execute('SELECT count(*) c FROM documents').fetchone()['c']
        ready = con.execute("SELECT count(*) c FROM documents WHERE status IN ('ready','partial')").fetchone()['c']
    print(f'库内合计 {total} 篇（可检索 {ready} 篇）')
    return 0


if __name__ == '__main__':
    sys.exit(main())

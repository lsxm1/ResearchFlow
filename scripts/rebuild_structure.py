"""重建已入库文献的版面结构。

用途：`structure.py` 的版面判定是"解析时"生效的。改了判定规则之后，
已经在库里的文献仍然是按旧规则切的块——比如参考文献区被误判成正文、
附录标题混进文献条目。这些不会自己变好，必须重跑一次结构重建。

    RF_DATA_DIR=<项目>/data .venv/Scripts/python.exe scripts/rebuild_structure.py
    RF_DATA_DIR=<项目>/data .venv/Scripts/python.exe scripts/rebuild_structure.py --only 1706.03762

只重算 blocks 与 chunks 的结构字段，不重新解析 PDF、不重新 OCR。
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app.config import DB  # noqa: E402
from app.db import connect, init_db  # noqa: E402
from app.documents import build_structure  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='只重建这个 arXiv 编号或 document_id')
    args = parser.parse_args()

    init_db()
    with connect() as con:
        rows = con.execute("SELECT id,title,arxiv_id FROM documents WHERE archived=0 "
                           "AND status IN ('ready','partial') ORDER BY created_at").fetchall()
    if args.only:
        rows = [row for row in rows if args.only in (row['arxiv_id'], row['id'])]
    if not rows:
        print(f'库 {DB} 里没有可重建的文献')
        return 1

    for row in rows:
        before = counts(row['id'])
        build_structure(row['id'])
        after = counts(row['id'])
        print(f"{(row['arxiv_id'] or row['id'])[:14]:14} {(row['title'] or '')[:34]:34} "
              f"reference {before['ref']:>3} → {after['ref']:<3} "
              f"| 总块 {before['all']} → {after['all']}")
    print(f'\n完成，共 {len(rows)} 篇。库：{DB}')
    return 0


def counts(doc_id):
    with connect() as con:
        ref = con.execute("SELECT count(*) FROM chunks WHERE document_id=? AND kind='reference'",
                          (doc_id,)).fetchone()[0]
        all_ = con.execute('SELECT count(*) FROM chunks WHERE document_id=?', (doc_id,)).fetchone()[0]
    return {'ref': ref, 'all': all_}


if __name__ == '__main__':
    os.environ.setdefault('RF_DATA_DIR', str(ROOT / 'data'))
    sys.exit(main())
